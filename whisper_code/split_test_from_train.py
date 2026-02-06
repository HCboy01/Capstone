"""
train_dataset에서 검증 데이터 개수만큼 무작위로 test set을 분리하여 저장하는 스크립트
- 기존 train_dataset, eval_dataset은 그대로 두고, test_dataset만 새로 생성
- test set은 /root/capstone/.cache/whisper_datasets/test_dataset에 저장
"""
import os
import random
from datasets import load_from_disk

CACHE_DIR = "/root/capstone/.cache/whisper_datasets"
train_path = os.path.join(CACHE_DIR, "train_dataset")
eval_path = os.path.join(CACHE_DIR, "eval_dataset")
test_path = os.path.join(CACHE_DIR, "test_dataset")

# 데이터 로드
train_dataset = load_from_disk(train_path)
eval_dataset = load_from_disk(eval_path)

print(f"원본 훈련 데이터: {len(train_dataset)}개")
print(f"검증 데이터: {len(eval_dataset)}개")

test_size = len(eval_dataset)
total_train = len(train_dataset)

# 인덱스 섞어서 test set 분리
test_indices = list(range(total_train))
random.seed(42)
random.shuffle(test_indices)
test_indices = test_indices[:test_size]

# test set 생성 및 저장
test_dataset = train_dataset.select(test_indices)
test_dataset.save_to_disk(test_path)
print(f"테스트 데이터셋({len(test_dataset)}개) 저장 완료: {test_path}")
