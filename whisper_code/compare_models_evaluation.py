"""
Whisper Fine-tuned LoRA 모델 vs 일반 Whisper 모델 평가 코드
- BERTScore, CER, WER 계산
- standard_sample_034 데이터셋 사용
"""
import os
import torch
import json
import librosa
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel, PeftConfig
import evaluate
import logging
from tqdm import tqdm
from datetime import datetime

# ===============================================
# 경로 설정
# ===============================================
BASE_MODEL_PATH = "/root/capstone/models/stt/whisper-large-v3"
LORA_ADAPTER_PATH = "/root/capstone/whisper_lora_output/final_model_3epoch"
TEST_DATASET_PATH = "/root/capstone/processed_data/standard_sample_034"

# ===============================================
# 설정
# ===============================================
MAX_SAMPLES = 100  # 평가할 샘플 수 (전체 데이터 평가시 None으로 설정)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "/root/capstone/whisper_code/evaluation_results"

# 출력 디렉토리 생성
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 로그 파일 설정
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = os.path.join(OUTPUT_DIR, f"model_comparison_{timestamp}.log")
logging.basicConfig(
    filename=log_filename,
    filemode="w",
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger().addHandler(console)

logging.info("=" * 80)
logging.info("Whisper Model Comparison: Base vs LoRA Fine-tuned")
logging.info("=" * 80)

# ===============================================
# 1. 데이터셋 로드
# ===============================================
logging.info("\n[1/5] 테스트 데이터셋 로드 중...")

# manifest.json 파일에서 데이터 로드
manifest_path = os.path.join(TEST_DATASET_PATH, "manifest.json")
if not os.path.exists(manifest_path):
    logging.error(f"  ✗ manifest.json 파일을 찾을 수 없습니다: {manifest_path}")
    raise FileNotFoundError(f"manifest.json not found at {manifest_path}")

with open(manifest_path, 'r', encoding='utf-8') as f:
    test_samples = json.load(f)

if MAX_SAMPLES is not None:
    test_samples = test_samples[:min(MAX_SAMPLES, len(test_samples))]
    
sample_count = len(test_samples)
logging.info(f"  ✓ 테스트 데이터셋 로드 완료: {sample_count}개 샘플")

# ===============================================
# 2. Processor 및 Base Model 로드
# ===============================================
logging.info("\n[2/5] Base Whisper 모델 로드 중...")
processor = WhisperProcessor.from_pretrained(BASE_MODEL_PATH, language="Korean", task="transcribe")
base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_PATH).to(DEVICE)
base_model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
base_model.config.use_cache = True
base_model.eval()
logging.info(f"  ✓ Base 모델 로드 완료 (Device: {DEVICE})")

# ===============================================
# 3. LoRA Fine-tuned Model 로드
# ===============================================
logging.info("\n[3/5] LoRA Fine-tuned 모델 로드 중...")
try:
    # LoRA 어댑터가 있는지 확인
    adapter_config_path = os.path.join(LORA_ADAPTER_PATH, "adapter_config.json")
    
    if os.path.exists(adapter_config_path):
        # LoRA 어댑터 적용
        logging.info("  - LoRA 어댑터 발견, 적용 중...")
        lora_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_PATH).to(DEVICE)
        lora_model = PeftModel.from_pretrained(lora_model, LORA_ADAPTER_PATH)
        lora_model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
        lora_model.config.use_cache = True
        lora_model.eval()
        logging.info("  ✓ LoRA 모델 로드 완료 (어댑터 적용)")
    else:
        # Full fine-tuned 모델
        logging.info("  - Full fine-tuned 모델 로드 중...")
        lora_model = WhisperForConditionalGeneration.from_pretrained(LORA_ADAPTER_PATH).to(DEVICE)
        lora_model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
        lora_model.config.use_cache = True
        lora_model.eval()
        logging.info("  ✓ Full fine-tuned 모델 로드 완료")
        
except Exception as e:
    logging.error(f"  ✗ LoRA 모델 로드 실패: {str(e)}")
    raise

# ===============================================
# 4. 평가 지표 준비
# ===============================================
logging.info("\n[4/5] 평가 지표 로드 중...")
cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")
bertscore_metric = evaluate.load("bertscore")
logging.info("  ✓ CER, WER, BERTScore 로드 완료")

# ===============================================
# 5. 추론 및 평가
# ===============================================
logging.info("\n[5/5] 모델 추론 시작...")
logging.info("=" * 80)

y_true = []
y_pred_base = []
y_pred_lora = []

for idx, sample in enumerate(tqdm(test_samples, desc="추론 진행", total=sample_count)):
    try:
        # 음성 파일 로드
        audio_path = os.path.join(TEST_DATASET_PATH, sample["audio"])
        if not os.path.exists(audio_path):
            logging.warning(f"  ⚠ 오디오 파일 없음: {audio_path}")
            continue
        
        # librosa로 음성 로드 (16kHz로 리샘플링)
        audio_array, sampling_rate = librosa.load(audio_path, sr=16000)
        
        # Whisper processor로 전처리
        input_features = processor(audio_array, sampling_rate=16000, return_tensors="pt").input_features
        input_tensor = input_features.to(DEVICE)
        
        # Base 모델 추론
        with torch.no_grad():
            base_pred_ids = base_model.generate(input_tensor)
        base_pred_text = processor.tokenizer.decode(base_pred_ids[0], skip_special_tokens=True)
        y_pred_base.append(base_pred_text)
        
        # LoRA 모델 추론
        with torch.no_grad():
            lora_pred_ids = lora_model.generate(input_tensor)
        lora_pred_text = processor.tokenizer.decode(lora_pred_ids[0], skip_special_tokens=True)
        y_pred_lora.append(lora_pred_text)
        
        # Ground Truth
        gt_text = sample["text"]
        y_true.append(gt_text)
        
        if (idx + 1) % 50 == 0:
            logging.info(f"  진행: {idx+1}/{sample_count}개 완료")
            
    except Exception as e:
        logging.error(f"  ✗ 샘플 {idx} 처리 중 오류: {str(e)}")
        continue

logging.info(f"  ✓ 추론 완료: {len(y_true)}개 샘플 처리")

# ===============================================
# 6. 지표 계산
# ===============================================
logging.info("\n평가 지표 계산 중...")

# Base 모델 평가
base_cer = cer_metric.compute(predictions=y_pred_base, references=y_true)
base_wer = wer_metric.compute(predictions=y_pred_base, references=y_true)
base_bertscore = bertscore_metric.compute(predictions=y_pred_base, references=y_true, lang="ko")
base_f1_avg = sum(base_bertscore['f1']) / len(base_bertscore['f1'])

# LoRA 모델 평가
lora_cer = cer_metric.compute(predictions=y_pred_lora, references=y_true)
lora_wer = wer_metric.compute(predictions=y_pred_lora, references=y_true)
lora_bertscore = bertscore_metric.compute(predictions=y_pred_lora, references=y_true, lang="ko")
lora_f1_avg = sum(lora_bertscore['f1']) / len(lora_bertscore['f1'])

# ===============================================
# 7. 결과 출력 및 저장
# ===============================================
logging.info("\n" + "=" * 80)
logging.info("평가 결과")
logging.info("=" * 80)

result_msg = f"""
┌─────────────────────────────────────────────────────────────────┐
│                      모델 성능 비교                              │
└─────────────────────────────────────────────────────────────────┘

📊 [Base Whisper 모델]
   • CER (Character Error Rate)    : {base_cer:.4f}
   • WER (Word Error Rate)          : {base_wer:.4f}
   • BERTScore (F1 평균)            : {base_f1_avg:.4f}

📊 [LoRA Fine-tuned 모델]
   • CER (Character Error Rate)    : {lora_cer:.4f}
   • WER (Word Error Rate)          : {lora_wer:.4f}
   • BERTScore (F1 평균)            : {lora_f1_avg:.4f}

📈 [성능 향상]
   • CER 개선                       : {base_cer - lora_cer:+.4f} ({((base_cer - lora_cer) / max(base_cer, 1e-9)) * 100:+.2f}%)
   • WER 개선                       : {base_wer - lora_wer:+.4f} ({((base_wer - lora_wer) / max(base_wer, 1e-9)) * 100:+.2f}%)
   • BERTScore 개선                 : {lora_f1_avg - base_f1_avg:+.4f} ({((lora_f1_avg - base_f1_avg) / max(base_f1_avg, 1e-9)) * 100:+.2f}%)

📋 [평가 정보]
   • 테스트 샘플 수                 : {len(y_true)}개
   • Base 모델 경로                 : {BASE_MODEL_PATH}
   • LoRA 모델 경로                 : {LORA_ADAPTER_PATH}
   • 평가 일시                      : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

"""

logging.info(result_msg)

# ===============================================
# 8. 상세 결과 저장 (JSON)
# ===============================================
results_json_path = os.path.join(OUTPUT_DIR, f"results_{timestamp}.json")
results_data = {
    "timestamp": datetime.now().isoformat(),
    "test_samples": len(y_true),
    "base_model": {
        "path": BASE_MODEL_PATH,
        "cer": float(base_cer),
        "wer": float(base_wer),
        "bertscore_f1": float(base_f1_avg)
    },
    "lora_model": {
        "path": LORA_ADAPTER_PATH,
        "cer": float(lora_cer),
        "wer": float(lora_wer),
        "bertscore_f1": float(lora_f1_avg)
    },
    "improvement": {
        "cer_diff": float(base_cer - lora_cer),
        "cer_percent": float(((base_cer - lora_cer) / max(base_cer, 1e-9)) * 100),
        "wer_diff": float(base_wer - lora_wer),
        "wer_percent": float(((base_wer - lora_wer) / max(base_wer, 1e-9)) * 100),
        "bertscore_diff": float(lora_f1_avg - base_f1_avg),
        "bertscore_percent": float(((lora_f1_avg - base_f1_avg) / max(base_f1_avg, 1e-9)) * 100)
    }
}

with open(results_json_path, 'w', encoding='utf-8') as f:
    json.dump(results_data, f, ensure_ascii=False, indent=2)

logging.info(f"\n✓ JSON 결과 저장: {results_json_path}")

# ===============================================
# 9. 샘플별 상세 결과 저장
# ===============================================
samples_txt_path = os.path.join(OUTPUT_DIR, f"samples_detail_{timestamp}.txt")
with open(samples_txt_path, "w", encoding="utf-8") as f:
    f.write("=" * 100 + "\n")
    f.write("샘플별 상세 결과 (Base vs LoRA Fine-tuned)\n")
    f.write("=" * 100 + "\n\n")
    
    for i in range(len(y_true)):
        f.write(f"[샘플 {i+1}/{len(y_true)}]\n")
        f.write(f"정답(GT)        : {y_true[i]}\n")
        f.write(f"Base 예측      : {y_pred_base[i]}\n")
        f.write(f"LoRA 예측      : {y_pred_lora[i]}\n")
        f.write(f"Base BERTScore : {base_bertscore['f1'][i]:.4f}\n")
        f.write(f"LoRA BERTScore : {lora_bertscore['f1'][i]:.4f}\n")
        f.write(f"BERTScore 개선 : {lora_bertscore['f1'][i] - base_bertscore['f1'][i]:+.4f}\n")
        f.write("-" * 100 + "\n\n")

logging.info(f"✓ 샘플별 상세 결과 저장: {samples_txt_path}")

logging.info("\n" + "=" * 80)
logging.info("✓ 모든 평가 작업 완료!")
logging.info(f"✓ 결과 저장 위치: {OUTPUT_DIR}")
logging.info("=" * 80)
