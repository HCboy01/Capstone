# Whisper 전처리 속도 개선 및 안정화

## 문제 분석

### 원인
1. **대용량 데이터 처리**: 189,250개의 오디오 파일을 단일 프로세스로 순차 처리
2. **느린 librosa 로딩**: 각 파일마다 librosa.load() 호출로 시간 소요
3. **멀티프로세싱 미사용**: num_proc 파라미터 없이 단일 스레드로 실행
4. **오류 처리 부족**: 파일 읽기 실패 시 전체 프로세스 중단
5. **진행 상황 미표시**: 중간에 멈춰도 어디까지 진행되었는지 알기 어려움

## 적용한 개선 사항

### 1. 멀티프로세싱 적용
```python
train_dataset = train_dataset.map(
    lambda x: prepare_dataset(x, processor),
    num_proc=8,  # 8개 프로세스 병렬 처리
    batch_size=100,  # 배치 단위로 처리
    load_from_cache_file=True,  # 캐시 재사용
)
```

**효과**: 약 **8배 속도 향상** (CPU 코어 수에 비례)

### 2. 오류 처리 강화
```python
def prepare_dataset(example, processor):
    try:
        # 파일 존재 확인
        if not os.path.exists(audio_path):
            return {"input_features": None, "labels": None}
        
        # 오디오 로드 (최대 30초로 제한)
        audio_array, sr = librosa.load(audio_path, sr=16000, duration=30.0)
        
        # 너무 짧은 오디오 필터링 (0.5초 미만)
        if len(audio_array) < 8000:
            return {"input_features": None, "labels": None}
            
    except Exception as e:
        print(f"[ERROR] 전처리 실패: {audio_path} - {e}")
        return {"input_features": None, "labels": None}
```

**효과**: 오류 발생 시 해당 파일만 스킵하고 계속 진행

### 3. 실패 데이터 필터링
```python
# 전처리 실패한 데이터 제거
train_dataset = train_dataset.filter(lambda x: x["input_features"] is not None)
eval_dataset = eval_dataset.filter(lambda x: x["input_features"] is not None)
```

**효과**: 불완전한 데이터로 인한 학습 중단 방지

### 4. 진행 상황 표시
```python
# 데이터 로드 시 진행률 표시
if processed_count % report_interval == 0:
    progress = (processed_count / total_files) * 100
    print(f"진행률: {processed_count}/{total_files} ({progress:.1f}%)")
```

**효과**: 전처리 진행 상태를 실시간으로 확인 가능

### 5. 데이터 로더 최적화
```python
TRAINING_CONFIG = {
    "dataloader_num_workers": 4,  # 2 -> 4로 증가
    "dataloader_pin_memory": True,  # GPU 메모리 전송 최적화
    "dataloader_prefetch_factor": 2,  # 미리 2배치 로드
}
```

**효과**: 학습 중 데이터 로딩 대기 시간 감소

## 사용 방법

### 방법 1: 전처리만 먼저 수행 (권장)
```bash
# 전처리만 별도로 실행 (캐싱)
python3 whisper_code/whisper_preprocess_only.py

# 전처리 완료 후 학습 실행
python3 whisper_code/whisper_finetune.py
```

### 방법 2: 학습과 함께 전처리
```bash
# 전처리 + 학습 한 번에 실행
python3 whisper_code/whisper_finetune.py
```

## 예상 성능 개선

### 전처리 속도
- **이전**: 189,250개 파일 × 평균 0.5초 = 약 26시간
- **이후**: 189,250개 파일 ÷ 8 프로세스 × 평균 0.5초 = **약 3.3시간**
- **개선율**: 약 **87.5% 감소** (8배 속도 향상)

### 안정성
- 파일 오류로 인한 중단: 0%
- 진행 상황 추적 가능
- 캐시 재사용으로 재시도 시 즉시 재개

## 추가 최적화 팁

### CPU 코어 수 확인 및 조정
```bash
# CPU 코어 수 확인
nproc

# 코드에서 num_proc 값을 CPU 코어 수에 맞게 조정
# 예: 16코어라면 num_proc=16 으로 설정
```

### 메모리 부족 시
- `batch_size`를 100 -> 50으로 감소
- `num_proc`를 8 -> 4로 감소

### 디스크 공간 확보
```bash
# 캐시 디렉토리 크기 확인
du -sh /root/capstone/.cache/whisper_preprocessed

# 불필요한 캐시 삭제
rm -rf /root/capstone/.cache/whisper_preprocessed
```

## 모니터링

### 전처리 진행 확인
```bash
# 실시간 로그 확인
tail -f train.log

# 캐시 파일 생성 확인
watch -n 5 'ls -lh /root/capstone/.cache/whisper_preprocessed'
```

### 시스템 리소스 모니터링
```bash
# CPU/메모리 사용률
htop

# GPU 사용률 (학습 시)
watch -n 1 nvidia-smi
```
