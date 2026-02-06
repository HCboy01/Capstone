#!/usr/bin/env python3
"""
Whisper 데이터 전처리 전용 스크립트
- 전처리 후 데이터셋을 디스크에 저장
- 학습 시 재사용 가능

실행:
  python3 whisper_preprocess.py
"""

import os
from pathlib import Path
from typing import Dict, Any, Tuple, Set

import librosa
from datasets import Dataset
from transformers import WhisperProcessor, set_seed


# =========================
# Paths
# =========================
MODEL_PATH = "/root/capstone/models/stt/whisper-large-v3"
DATA_PATH = "/root/capstone/processed_data/whisper_data"
LONG_AUDIO_LIST_PATH = "/root/capstone/long_audio_list.txt"
CACHE_DIR = "/root/capstone/.cache/whisper_datasets"

# =========================
# Data sampling (빠른 실험용)
# =========================
DATA_SAMPLE_RATIO = None  # 전체 데이터 사용
# DATA_SAMPLE_RATIO = 0.2  # 1/5 데이터만 사용 (빠른 실험용)

# 멀티프로세싱 설정
NUM_PROC = None  # None = 단일 프로세스 (안정적)


def load_long_audio_set(path: str) -> Set[str]:
    """30초 초과 wav 파일명 set 로드"""
    long_set: Set[str] = set()
    if not path or not os.path.exists(path):
        print(f"[INFO] long audio list 없음: {path}")
        return long_set

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fname = line.split()[0]
            long_set.add(fname)

    print(f"[INFO] 30초 초과 파일 목록 로드: {len(long_set)}개")
    return long_set


def load_dataset_from_directory(
    data_path: str,
    split_ratio: float = 0.9,
    long_audio_list_path: str = LONG_AUDIO_LIST_PATH
) -> Tuple[Dataset, Dataset]:
    """디렉토리에서 음성 파일/라벨을 로드하여 Dataset 생성"""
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
    
    processed_count = 0
    report_interval = max(1000, total_files // 100)
    
    for audio_file in audio_files:
        processed_count += 1
        
        if processed_count % report_interval == 0:
            progress = (processed_count / total_files) * 100
            print(f"진행률: {processed_count}/{total_files} ({progress:.1f}%)")
        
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
    
    # 데이터 샘플링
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


def prepare_dataset(example: Dict[str, Any], processor: WhisperProcessor) -> Dict[str, Any]:
    """librosa로 오디오 로드 + feature 추출 + tokenizer"""
    try:
        audio_path = example["audio_path"]

        if not os.path.exists(audio_path):
            print(f"[WARNING] 파일 없음: {audio_path}")
            return {}  # 빈 딕셔너리 반환

        audio_array, sr = librosa.load(audio_path, sr=16000, duration=30.0)

        if len(audio_array) < 8000:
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


def main():
    print("=" * 60)
    print("Whisper 데이터 전처리")
    print("=" * 60)

    set_seed(42)

    # 1) Processor 로드
    print("\n[1/4] Processor 로드...")
    processor = WhisperProcessor.from_pretrained(
        MODEL_PATH,
        language="Korean",
        task="transcribe"
    )
    print(f"✓ Processor 로드 완료")

    # 2) Dataset 로드
    print("\n[2/4] 데이터셋 로드...")
    train_dataset, eval_dataset = load_dataset_from_directory(
        DATA_PATH,
        split_ratio=0.9,
        long_audio_list_path=LONG_AUDIO_LIST_PATH
    )

    # 3) Preprocess
    print("\n[3/4] 데이터 전처리 (librosa)...")
    print("훈련 데이터 전처리 중...")
    
    # 더 작은 배치로 나눠서 처리하고 중간 저장 (메모리 부족 방지)
    from datasets import Dataset, concatenate_datasets
    import gc
    
    BATCH_SIZE = 500  # 1000 -> 500으로 감소
    SAVE_INTERVAL = 10  # 10개 배치마다 중간 저장
    
    train_batches = []
    batch_count = 0
    
    for start_idx in range(0, len(train_dataset), BATCH_SIZE):
        end_idx = min(start_idx + BATCH_SIZE, len(train_dataset))
        print(f"  배치 처리: {start_idx}-{end_idx}/{len(train_dataset)}")
        
        batch_processed = []
        for idx in range(start_idx, end_idx):
            result = prepare_dataset(train_dataset[idx], processor)
            if result:  # 빈 dict가 아니면 추가
                batch_processed.append(result)
        
        if batch_processed:
            train_batches.append(Dataset.from_list(batch_processed))
            batch_count += 1
            
            # 중간 저장 (메모리 해제)
            if batch_count % SAVE_INTERVAL == 0:
                print(f"  [중간 저장] {batch_count}개 배치 병합 중...")
                temp_dataset = concatenate_datasets(train_batches)
                train_batches = [temp_dataset]
                gc.collect()  # 가비지 컬렉션
    
    train_dataset = concatenate_datasets(train_batches) if train_batches else Dataset.from_list([])
    print(f"✓ 훈련 데이터 전처리 완료: {len(train_dataset)}개")
    
    print("검증 데이터 전처리 중...")
    eval_batches = []
    batch_count = 0
    
    for start_idx in range(0, len(eval_dataset), BATCH_SIZE):
        end_idx = min(start_idx + BATCH_SIZE, len(eval_dataset))
        print(f"  배치 처리: {start_idx}-{end_idx}/{len(eval_dataset)}")
        
        batch_processed = []
        for idx in range(start_idx, end_idx):
            result = prepare_dataset(eval_dataset[idx], processor)
            if result:  # 빈 dict가 아니면 추가
                batch_processed.append(result)
        
        if batch_processed:
            eval_batches.append(Dataset.from_list(batch_processed))
            batch_count += 1
            
            # 중간 저장
            if batch_count % SAVE_INTERVAL == 0:
                print(f"  [중간 저장] {batch_count}개 배치 병합 중...")
                temp_dataset = concatenate_datasets(eval_batches)
                eval_batches = [temp_dataset]
                gc.collect()
    
    eval_dataset = concatenate_datasets(eval_batches) if eval_batches else Dataset.from_list([])
    print(f"✓ 검증 데이터 전처리 완료: {len(eval_dataset)}개")

    # 4) 데이터셋 저장
    print(f"\n[4/4] 전처리된 데이터셋 저장 중... ({CACHE_DIR})")
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    train_dataset.save_to_disk(os.path.join(CACHE_DIR, "train_dataset"))
    eval_dataset.save_to_disk(os.path.join(CACHE_DIR, "eval_dataset"))
    
    print("\n" + "=" * 60)
    print("전처리 완료!")
    print("=" * 60)
    print(f"훈련 데이터: {len(train_dataset)}개")
    print(f"검증 데이터: {len(eval_dataset)}개")
    print(f"저장 위치: {CACHE_DIR}")
    print("=" * 60)
    print("\n다음 단계: python3 whisper_train.py 로 학습 시작")


if __name__ == "__main__":
    main()
