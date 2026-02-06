#!/usr/bin/env python3
"""
Whisper 학습 전용 스크립트
- 전처리된 데이터셋을 로드하여 학습만 수행
- whisper_preprocess.py 를 먼저 실행해야 함

실행:
  python3 whisper_train.py

nohup:
  nohup python3 whisper_train.py > train.log 2>&1 &
"""

import os
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import evaluate
from datasets import load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    set_seed,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model


# =========================
# Paths
# =========================
MODEL_PATH = "/root/capstone/models/stt/whisper-large-v3"
CACHE_DIR = "/root/capstone/.cache/whisper_datasets"
OUTPUT_DIR = "/root/capstone/whisper_lora_output"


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
# Dynamic eval_steps calculation
# =========================
def calculate_eval_steps(dataset_size: int, batch_size: int = 16, evals_per_epoch: int = 3) -> int:
    """
    에포크당 평가 횟수를 기준으로 eval_steps 계산
    
    Args:
        dataset_size: 훈련 데이터 크기
        batch_size: 배치 크기
        evals_per_epoch: 에포크당 원하는 평가 횟수 (3-5 추천)
    
    Returns:
        eval_steps
    """
    steps_per_epoch = (dataset_size + batch_size - 1) // batch_size
    eval_steps = max(steps_per_epoch // evals_per_epoch, 500)
    return eval_steps


# ✅ 훈련 데이터 크기 기반 동적 계산
DATASET_SIZE = 135126
BATCH_SIZE = 16
EVAL_STEPS = calculate_eval_steps(DATASET_SIZE, BATCH_SIZE, evals_per_epoch=3)


# =========================
# Training config
# =========================
TRAINING_CONFIG = {
    "output_dir": OUTPUT_DIR,

    "per_device_train_batch_size": BATCH_SIZE,
    "per_device_eval_batch_size": 32,  # ✅ 배치 크기 (OOM 방지)
    "gradient_accumulation_steps": 1,

    "learning_rate": 5e-5,
    "warmup_steps": 500,

    "num_train_epochs": 3,

    # ✅ 평가 빈도 감소 (에포크마다 1회만)
    "eval_strategy": "steps",
    "eval_steps": EVAL_STEPS,  # ✅ 에포크당 3회 평가
    
    "save_strategy": "steps",
    "save_steps": EVAL_STEPS,  # ✅ eval과 동기화
    "save_total_limit": 3,

    "logging_steps": 50,

    # ✅ A100 권장: bf16
    "bf16": True,
    "fp16": False,

    "gradient_checkpointing": False,  # False로 변경 (LoRA와 충돌 방지)

    "predict_with_generate": True,
    "generation_max_length": 128,  # ✅ 한국어 발화 커버
    "generation_num_beams": 1,  # ✅ GPU 최적화

    "load_best_model_at_end": True,
    "metric_for_best_model": "cer",
    "greater_is_better": False,

    "report_to": ["tensorboard"],

    "seed": 42,
    "data_seed": 42,

    # ✅ 데이터 로딩 병목 해결: num_workers 증가
    "dataloader_num_workers": 8,  # ← CPU 워커로 데이터 병렬 로딩 (GPU 작업 중 동시 진행)
    "dataloader_pin_memory": True,  # ← CPU 메모리 고정으로 GPU 전송 빠르게
    "dataloader_prefetch_factor": 2,  # ← 미리 데이터 준비
}


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Whisper용 collator"""
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = []
        for f in features:
            feat = f["input_features"]
            if not isinstance(feat, torch.Tensor):
                feat = torch.tensor(feat, dtype=torch.bfloat16)  # ✅ 여기서 bf16로 생성
            else:
                feat = feat.to(torch.bfloat16)  # ✅ tensor면 bf16으로 변환
            input_features.append(feat)

        batch = {"input_features": torch.stack(input_features).to(torch.bfloat16)}  # ✅ stack 후에도 보장

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # BOS 제거
        if labels.size(1) > 0:
            bos = self.processor.tokenizer.bos_token_id
            if (labels[:, 0] == bos).all().cpu().item():
                labels = labels[:, 1:]

        batch["labels"] = labels
        
        # ✅ Trainer가 자동으로 GPU로 전송하므로 여기서는 처리 안 함
        # (worker 프로세스에서 CUDA를 사용할 수 없기 때문)
        
        return batch



def compute_metrics(pred, processor: WhisperProcessor, metric):
    """CER 계산"""
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    cer = 100.0 * metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer}


def main():
    print("=" * 60)
    print("Whisper Large-v3 LoRA Fine-tuning")
    print("=" * 60)

    set_seed(TRAINING_CONFIG["seed"])

    # ✅ GPU sanity check (진짜 CUDA 붙었는지)
    print("\n[GPU Check]")
    print("torch.cuda.is_available():", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("initial allocated(MB):", torch.cuda.memory_allocated(0) / 1024**2)
        print("initial reserved(MB):", torch.cuda.memory_reserved(0) / 1024**2)

    # 1) Processor & Model
    print("\n[1/5] 모델 및 프로세서 로드...")
    processor = WhisperProcessor.from_pretrained(
        MODEL_PATH,
        language="Korean",
        task="transcribe"
    )

    # ✅ device_map="auto" 제거: 단일 A100이면 cuda:0에 확실히 올리는 게 더 안정적/빠른 경우 많음
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,  # ✅ bf16로 로드
    ).to("cuda")

    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="ko",
        task="transcribe"
    )

    model.config.use_cache = True
    print(f"✓ 모델 로드 완료: {MODEL_PATH}")
    print("model param device:", next(model.parameters()).device)  # ✅ cuda 확인

    # 2) Apply LoRA
    print("\n[2/5] LoRA 설정...")

    for param in model.parameters():
        param.requires_grad = False

    lora_config = LoraConfig(
        r=LORA_CONFIG["r"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        target_modules=LORA_CONFIG["target_modules"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        bias=LORA_CONFIG["bias"],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"학습 가능한 파라미터 수: {trainable_params:,}")

    # 3) 전처리된 Dataset 로드
    print(f"\n[3/5] 전처리된 데이터셋 로드... ({CACHE_DIR})")

    train_path = os.path.join(CACHE_DIR, "train_dataset")
    eval_path = os.path.join(CACHE_DIR, "eval_dataset")

    if not os.path.exists(train_path) or not os.path.exists(eval_path):
        print(f"\n❌ 오류: 전처리된 데이터셋이 없습니다!")
        print(f"먼저 다음 명령을 실행하세요:")
        print(f"  python3 whisper_preprocess.py")
        return

    train_dataset = load_from_disk(train_path)
    eval_dataset = load_from_disk(eval_path)

    print(f"✓ 데이터셋 로드 완료")
    print(f"  훈련 데이터: {len(train_dataset)}개")
    print(f"  검증 데이터: {len(eval_dataset)}개")

    # 4) Trainer 설정
    print("\n[4/5] 트레이너 설정...")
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
        tokenizer=processor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.01)],
    )

    print("✓ 트레이너 설정 완료")

    # 5) Train
    print("\n[5/5] 학습 시작...")
    print(f"출력 디렉토리: {OUTPUT_DIR}")
    print(f"배치: {TRAINING_CONFIG['per_device_train_batch_size']} | grad_acc: {TRAINING_CONFIG['gradient_accumulation_steps']}")
    print(f"epochs: {TRAINING_CONFIG['num_train_epochs']} | lr: {TRAINING_CONFIG['learning_rate']}")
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
        torch_dtype=torch.bfloat16,  # ✅ bf16
    ).to("cuda")  # ✅ cuda 강제
    baseline_model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
    baseline_model.config.use_cache = True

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


if __name__ == "__main__":
    main()
