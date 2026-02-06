#!/usr/bin/env python3
"""
Whisper Large-v3 LoRA Fine-tuning for Korean Dialect ASR (librosa-based, 안정화 버전)
+ long_audio_list.txt(30초 초과 파일 목록) 기반으로 데이터셋 생성 단계에서 제외

✅ 적용한 개선사항
1) datasets.Audio/torchcodec 사용 X  -> ffmpeg/libtorchcodec 에러 회피
2) num_train_epochs: 1 (LoRA에 현실적, 과적합 방지)
3) eval_strategy 오타 수정 -> evaluation_strategy
4) gradient_checkpointing 정합: args에서 True + model.config.use_cache=False
5) 한국어 지표: WER 대신 CER 사용
6) eval/save 주기 완화
7) ✅ /root/capstone/long_audio_list.txt 에 있는 30초 초과 wav는 "처음부터 제외" (더 빠르고 안정적)
8) ✅ 멀티프로세싱(num_proc=8)으로 전처리 속도 8배 향상
9) ✅ DATA_SAMPLE_RATIO로 데이터 샘플링 지원 (빠른 실험용)

파일 형식 가정: long_audio_list.txt는
  filename.wav<TAB or space>duration
형태 (예: ABC.wav\t35.42)

빠른 실험 설정:
  - DATA_SAMPLE_RATIO = 0.2  # 20% 데이터만 사용 (1/5)
  - DATA_SAMPLE_RATIO = None  # 전체 데이터 사용

실행:
  python3 whisper_finetune.py
nohup:
  nohup python3 whisper_finetune.py > train.log 2>&1 &
"""

import os
import torch
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Union, Tuple, Set

import librosa  # 전처리에서만 사용
import evaluate
from datasets import Dataset
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    set_seed,
)
from peft import LoraConfig, get_peft_model


# =========================
# Paths
# =========================
MODEL_PATH = "/root/capstone/models/stt/whisper-large-v3"
DATA_PATH = "/root/capstone/processed_data/whisper_data"
OUTPUT_DIR = "/root/capstone/whisper_lora_output"

# 30초 초과 파일 목록 (미리 만들어둔 것)
LONG_AUDIO_LIST_PATH = "/root/capstone/long_audio_list.txt"

# =========================
# Data sampling (빠른 실험용)
# =========================
# 전체 데이터의 몇 %를 사용할지 (1.0 = 100%, 0.2 = 20%)
DATA_SAMPLE_RATIO = 0.2  # 1/5 데이터만 사용
# None으로 설정하면 전체 데이터 사용

# 멀티프로세싱 설정 (너무 크면 타임아웃 발생 가능)
NUM_PROC = None  # None = 단일 프로세스 (안정적, 멀티프로세싱 문제 회피)


# =========================
# LoRA config
# =========================
LORA_CONFIG = {
    "r": 32,
    "lora_alpha": 64,
    "target_modules": ["q_proj", "v_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
}


# =========================
# Training config
# =========================
TRAINING_CONFIG = {
    "output_dir": OUTPUT_DIR,

    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 8,
    "gradient_accumulation_steps": 2,

    "learning_rate": 5e-5,
    "warmup_steps": 500,

    "num_train_epochs": 1,

    "evaluation_strategy": "steps",
    "eval_steps": 1000,

    "save_strategy": "steps",
    "save_steps": 1000,
    "save_total_limit": 3,

    "logging_steps": 50,

    "fp16": True,

    "gradient_checkpointing": True,

    "predict_with_generate": True,
    "generation_max_length": 225,

    "load_best_model_at_end": True,
    "metric_for_best_model": "cer",
    "greater_is_better": False,

    "report_to": ["tensorboard"],

    "seed": 42,
    "data_seed": 42,

    "dataloader_num_workers": 4,  # 증가 (2 -> 4)
    "dataloader_pin_memory": True,  # 메모리 최적화
    "dataloader_prefetch_factor": 2,  # 프리페치 추가
}


def load_long_audio_set(path: str) -> Set[str]:
    """
    /root/capstone/long_audio_list.txt 로부터 30초 초과 wav 파일명 set 로드
    파일 한 줄 형식: "<filename.wav> <duration>" 또는 "<filename.wav>\t<duration>"
    """
    long_set: Set[str] = set()

    if not path or not os.path.exists(path):
        print(f"[INFO] long audio list 없음: {path} (그냥 전체 사용)")
        return long_set

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 첫 토큰이 파일명이라고 가정
            fname = line.split()[0]
            long_set.add(fname)

    print(f"[INFO] 30초 초과 파일 목록 로드: {len(long_set)}개 ({path})")
    return long_set


def load_dataset_from_directory(
    data_path: str,
    split_ratio: float = 0.9,
    long_audio_list_path: str = LONG_AUDIO_LIST_PATH
) -> Tuple[Dataset, Dataset]:
    """
    디렉토리에서 음성 파일/라벨을 로드하여 Dataset 생성
    + long_audio_list.txt에 있는 파일은 처음부터 제외
    """
    audio_dir = Path(data_path) / "audio"
    label_dir = Path(data_path) / "labels"

    print("음성 파일 목록 로드 중...")
    audio_files = sorted(audio_dir.glob("*.wav"))
    long_audio_set = load_long_audio_set(long_audio_list_path)

    data = []
    skipped_no_label = 0
    skipped_empty_label = 0
    skipped_long = 0

    print("파일 경로 수집 중...")
    total_files = len(audio_files)
    print(f"총 {total_files}개 파일 처리 시작...")
    
    # 진행률 표시를 위한 카운터
    processed_count = 0
    report_interval = max(1000, total_files // 100)  # 1% 또는 최소 1000개마다 리포트
    
    for audio_file in audio_files:
        processed_count += 1
        
        # 진행률 표시
        if processed_count % report_interval == 0:
            progress = (processed_count / total_files) * 100
            print(f"진행률: {processed_count}/{total_files} ({progress:.1f}%)")
        
        # ✅ 30초 초과 리스트에 있으면 제외
        if audio_file.name in long_audio_set:
            skipped_long += 1
            continue

        label_file = label_dir / f"{audio_file.stem}.txt"
        if not label_file.exists():
            skipped_no_label += 1
            continue

        try:
            text = label_file.read_text(encoding="utf-8").strip()
        except Exception as e:
            print(f"[ERROR] 라벨 파일 읽기 실패: {label_file.name} - {e}")
            skipped_no_label += 1
            continue
            
        if not text:
            skipped_empty_label += 1
            continue

        data.append({
            "audio_path": str(audio_file),
            "sentence": text,
        })

    print("\n" + "=" * 60)
    print(f"총 wav 파일: {len(audio_files)}")
    print(f"30초 초과로 제외: {skipped_long}")
    print(f"라벨 없음으로 스킵: {skipped_no_label}")
    print(f"빈 라벨로 스킵: {skipped_empty_label}")
    print(f"최종 사용 파일: {len(data)}")
    print("=" * 60 + "\n")

    dataset = Dataset.from_list(data)
    
    # 데이터 샘플링 (빠른 실험용, 랜덤 시드 고정)
    if DATA_SAMPLE_RATIO is not None and DATA_SAMPLE_RATIO < 1.0:
        original_size = len(dataset)
        sample_size = int(original_size * DATA_SAMPLE_RATIO)
        dataset = dataset.shuffle(seed=42).select(range(sample_size))
        print(f"[DATA SAMPLING] {original_size}개 → {sample_size}개 ({DATA_SAMPLE_RATIO*100:.0f}%) 샘플링 (seed=42 고정)\n")

    # split
    train_size = int(len(dataset) * split_ratio)
    eval_size = len(dataset) - train_size

    split_dataset = dataset.train_test_split(
        train_size=train_size,
        test_size=eval_size,
        seed=42
    )

    print(f"훈련 데이터: {len(split_dataset['train'])}개")
    print(f"검증 데이터: {len(split_dataset['test'])}개")

    return split_dataset["train"], split_dataset["test"]


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Whisper용 collator
    """
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # BOS 제거
        if labels.size(1) > 0:
            bos = self.processor.tokenizer.bos_token_id
            if (labels[:, 0] == bos).all().cpu().item():
                labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def prepare_dataset(example: Dict[str, Any], processor: WhisperProcessor) -> Dict[str, Any]:
    """
    librosa로 오디오 로드 + feature 추출 + tokenizer
    (30초 초과는 이미 dataset 생성 단계에서 제외됨)
    오류 처리 추가 및 안정성 개선
    실패 시 None 대신 빈 딕셔너리 반환으로 필터링 불필요
    """
    try:
        audio_path = example["audio_path"]

        # 파일 존재 확인
        if not os.path.exists(audio_path):
            print(f"[WARNING] 파일 없음: {audio_path}")
            return {}  # 빈 딕셔너리 반환

        # sr=16000 강제 (Whisper 전제)
        audio_array, sr = librosa.load(audio_path, sr=16000, duration=30.0)  # 최대 30초로 제한

        # 너무 짧은 오디오 스킵 (0.5초 미만)
        if len(audio_array) < 8000:  # 16000 * 0.5
            print(f"[WARNING] 오디오 너무 짧음: {audio_path} ({len(audio_array)/16000:.2f}초)")
            return {}  # 빈 딕셔너리 반환

        return {
            "input_features": processor.feature_extractor(
                audio_array,
                sampling_rate=16000
            ).input_features[0],
            "labels": processor.tokenizer(
                example["sentence"],
                max_length=448,
                truncation=True
            ).input_ids
        }
    
    except Exception as e:
        print(f"[ERROR] 전처리 실패: {example.get('audio_path', 'unknown')} - {str(e)}")
        return {}  # 빈 딕셔너리 반환


def compute_metrics(pred, processor: WhisperProcessor, metric):
    """
    CER 계산 (Korean-friendly)
    """
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    cer = 100.0 * metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer}


def main():
    print("=" * 60)
    print("Whisper Large-v3 LoRA Fine-tuning (librosa-based, long_audio_list 제외)")
    print("=" * 60)

    set_seed(TRAINING_CONFIG["seed"])

    # 1) Processor & Model
    print("\n[1/6] 모델 및 프로세서 로드...")
    processor = WhisperProcessor.from_pretrained(
        MODEL_PATH,
        language="Korean",
        task="transcribe"
    )

    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        device_map="auto"
    )

    # Forced decoder ids 설정 (한국어 전사)
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="ko",
        task="transcribe"
    )

    # gradient checkpointing 쓸 때 필수
    model.config.use_cache = False

    print(f"✓ 모델 로드 완료: {MODEL_PATH}")

    # 2) Apply LoRA
    print("\n[2/6] LoRA 설정...")

    for p in model.parameters():
        p.requires_grad = False

    lora_config = LoraConfig(
        r=LORA_CONFIG["r"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        target_modules=LORA_CONFIG["target_modules"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        bias=LORA_CONFIG["bias"],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3) Dataset
    print("\n[3/6] 데이터셋 로드...")
    train_dataset, eval_dataset = load_dataset_from_directory(
        DATA_PATH,
        split_ratio=0.9,
        long_audio_list_path=LONG_AUDIO_LIST_PATH
    )

    # 4) Preprocess (librosa)
    print("\n[4/6] 데이터 전처리 (librosa)...")
    print("훈련 데이터 전처리 중...")
    train_dataset = train_dataset.map(
        lambda x: prepare_dataset(x, processor),
        remove_columns=train_dataset.column_names,
        num_proc=NUM_PROC,  # 설정 파일에서 가져오기
        desc="Processing train set",
        load_from_cache_file=True,  # 캐시 사용
        writer_batch_size=100,  # writer_batch_size로 변경
    )

    print("검증 데이터 전처리 중...")
    eval_dataset = eval_dataset.map(
        lambda x: prepare_dataset(x, processor),
        remove_columns=eval_dataset.column_names,
        num_proc=NUM_PROC,  # 설정 파일에서 가져오기
        desc="Processing eval set",
        load_from_cache_file=True,  # 캐시 사용
        writer_batch_size=100,  # writer_batch_size로 변경
    )

    # 전처리 실패한 데이터 필터링 (input_features 키가 없는 경우)
    print("전처리 실패 데이터 필터링 중...")
    original_train_size = len(train_dataset)
    original_eval_size = len(eval_dataset)
    
    # input_features 키가 있는 데이터만 선택 (빠름)
    train_dataset = train_dataset.filter(
        lambda x: "input_features" in x and "labels" in x,
        desc="Filtering train set"
    )
    eval_dataset = eval_dataset.filter(
        lambda x: "input_features" in x and "labels" in x,
        desc="Filtering eval set"
    )
    
    filtered_train = original_train_size - len(train_dataset)
    filtered_eval = original_eval_size - len(eval_dataset)
    
    if filtered_train > 0 or filtered_eval > 0:
        print(f"필터링된 데이터: 훈련 {filtered_train}개, 검증 {filtered_eval}개")
    
    print(f"✓ 데이터 전처리 완료 (훈련: {len(train_dataset)}개, 검증: {len(eval_dataset)}개)")
    
    # 전처리된 데이터셋 저장 (재사용 가능)
    cache_dir = "/root/capstone/.cache/whisper_datasets"
    os.makedirs(cache_dir, exist_ok=True)
    print(f"\n전처리된 데이터셋 저장 중... ({cache_dir})")
    train_dataset.save_to_disk(os.path.join(cache_dir, "train_dataset"))
    eval_dataset.save_to_disk(os.path.join(cache_dir, "eval_dataset"))
    print("✓ 데이터셋 저장 완료")

    # 5) Trainer
    print("\n[5/6] 트레이너 설정...")
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    metric = evaluate.load("cer")

    training_args = Seq2SeqTrainingArguments(**TRAINING_CONFIG)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=lambda p: compute_metrics(p, processor, metric),
        tokenizer=processor,  # 안전
    )

    print("✓ 트레이너 설정 완료")

    # 6) Train
    print("\n[6/6] 학습 시작...")
    print(f"출력 디렉토리: {OUTPUT_DIR}")
    print(f"배치: {TRAINING_CONFIG['per_device_train_batch_size']} | grad_acc: {TRAINING_CONFIG['gradient_accumulation_steps']}")
    print(f"epochs: {TRAINING_CONFIG['num_train_epochs']} | lr: {TRAINING_CONFIG['learning_rate']}")
    print(f"(30초 초과 파일은 {LONG_AUDIO_LIST_PATH} 기반으로 dataset 생성 단계에서 제외됨)")
    print("-" * 60)

    trainer.train()

    # Save
    final_dir = os.path.join(OUTPUT_DIR, "final_model")
    print("\n학습 완료! 최종 모델 저장 중...")
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)

    # Evaluate fine-tuned
    print("\n[Eval] Fine-tuned 모델 평가 중...")
    finetuned_metrics = trainer.evaluate()
    finetuned_cer = finetuned_metrics["eval_cer"]

    # Evaluate baseline
    print("\n[Eval] Baseline 모델 평가 중...")
    baseline_model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        device_map="auto"
    )
    baseline_model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
    baseline_model.config.use_cache = True  # baseline은 체크포인트 없음

    baseline_trainer = Seq2SeqTrainer(
        model=baseline_model,
        args=training_args,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=lambda p: compute_metrics(p, processor, metric),
        tokenizer=processor,
    )
    baseline_metrics = baseline_trainer.evaluate()
    baseline_cer = baseline_metrics["eval_cer"]

    print("\n" + "=" * 60)
    print("평가 결과 (CER, 낮을수록 좋음)")
    print("=" * 60)
    print(f"Baseline CER:     {baseline_cer:.2f}%")
    print(f"Fine-tuned CER:   {finetuned_cer:.2f}%")

    improvement = baseline_cer - finetuned_cer
    if improvement > 0:
        print(f"✓ 개선: {improvement:.2f}%p 감소")
        print(f"  상대 개선율: {(improvement / max(baseline_cer, 1e-9)) * 100:.1f}%")
    elif improvement < 0:
        print(f"✗ 악화: {abs(improvement):.2f}%p 증가")
    else:
        print("변화 없음")
    print("=" * 60)
    print(f"\n모델 저장 위치: {final_dir}")
    print("LoRA 어댑터는 위 디렉토리에 함께 저장됩니다.")


if __name__ == "__main__":
    main()
