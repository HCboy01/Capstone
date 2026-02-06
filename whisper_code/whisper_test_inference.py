"""
Whisper 모델로 test 데이터셋에 대해 STT 추론 후 CER, WER, Ko-BERTScore 계산 및 로깅
- baseline 모델과 3 에포크 fine-tuned 모델 동시 비교
- test 데이터: /root/capstone/.cache/whisper_datasets/test_dataset
"""
import os
import torch
from datasets import load_from_disk
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import evaluate
import logging
from tqdm import tqdm

# 경로 설정
BASELINE_MODEL_PATH = "/root/capstone/models/stt/whisper-large-v3"
FINETUNED_MODEL_PATH = "/root/capstone/whisper_lora_output/final_model_3epoch"
TEST_PATH = "/root/capstone/.cache/whisper_datasets/test_dataset"

# 데이터 로드
test_dataset = load_from_disk(TEST_PATH)
# test 데이터셋 앞 몇개만 사용
max_samples = 100
test_dataset = test_dataset.select(range(min(max_samples, len(test_dataset))))
sample_count = len(test_dataset)

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = WhisperProcessor.from_pretrained(BASELINE_MODEL_PATH, language="Korean", task="transcribe")

# 두 개의 모델 로드
print("=" * 60)
print("[Model Loading]")
print("=" * 60)

print("\n1. Baseline 모델 로드 중...")
baseline_model = WhisperForConditionalGeneration.from_pretrained(BASELINE_MODEL_PATH).to(device)
baseline_model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
baseline_model.config.use_cache = True
print("✓ Baseline 모델 로드 완료")

print("\n2. Fine-tuned 모델 (3 에포크) 로드 중...")
finetuned_model = WhisperForConditionalGeneration.from_pretrained(FINETUNED_MODEL_PATH).to(device)
finetuned_model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
finetuned_model.config.use_cache = True
print("✓ Fine-tuned 모델 로드 완료")

# 평가 지표 준비
cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")
bertscore_metric = evaluate.load("bertscore")

# 로그 파일 설정
logging.basicConfig(
    filename="whisper_test_inference.log",
    filemode="w",
    format="%(asctime)s %(levelname)s: %(message)s",
    level=logging.INFO
)

# 추론 및 평가
print("\n" + "=" * 60)
print("[Inference Progress]")
print("=" * 60 + "\n")

y_true = []
y_pred_baseline = []
y_pred_finetuned = []

for idx, sample in enumerate(tqdm(test_dataset, desc="Inference", total=sample_count)):
    # 이미 feature extractor를 거친 input_features 사용
    input_tensor = torch.tensor(sample["input_features"]).unsqueeze(0).to(device)
    
    # Baseline 모델 추론
    with torch.no_grad():
        baseline_pred_ids = baseline_model.generate(input_tensor)
    baseline_pred_text = processor.tokenizer.decode(baseline_pred_ids[0], skip_special_tokens=True)
    y_pred_baseline.append(baseline_pred_text)
    
    # Fine-tuned 모델 추론
    with torch.no_grad():
        finetuned_pred_ids = finetuned_model.generate(input_tensor)
    finetuned_pred_text = processor.tokenizer.decode(finetuned_pred_ids[0], skip_special_tokens=True)
    y_pred_finetuned.append(finetuned_pred_text)
    
    # Ground Truth
    gt_text = processor.tokenizer.decode(sample["labels"], skip_special_tokens=True)
    y_true.append(gt_text)
    
    if (idx+1) % 100 == 0:
        logging.info(f"진행: {idx+1}/{sample_count}개 완료")

# CER, WER 계산 - Baseline
baseline_cer = cer_metric.compute(predictions=y_pred_baseline, references=y_true)
baseline_wer = wer_metric.compute(predictions=y_pred_baseline, references=y_true)
baseline_bertscore = bertscore_metric.compute(predictions=y_pred_baseline, references=y_true, lang="ko")
baseline_f1_avg = sum(baseline_bertscore['f1']) / len(baseline_bertscore['f1'])

# CER, WER 계산 - Fine-tuned
finetuned_cer = cer_metric.compute(predictions=y_pred_finetuned, references=y_true)
finetuned_wer = wer_metric.compute(predictions=y_pred_finetuned, references=y_true)
finetuned_bertscore = bertscore_metric.compute(predictions=y_pred_finetuned, references=y_true, lang="ko")
finetuned_f1_avg = sum(finetuned_bertscore['f1']) / len(finetuned_bertscore['f1'])

# 결과 출력 및 로깅
print("\n" + "=" * 60)
print("Test Results - Baseline vs Fine-tuned (3 Epochs)")
print("=" * 60)

result_msg = f"""
[Baseline Model]
- Test CER: {baseline_cer:.4f}
- Test WER: {baseline_wer:.4f}
- Test Ko-BERTScore (F1 평균): {baseline_f1_avg:.4f}

[Fine-tuned Model (3 Epochs)]
- Test CER: {finetuned_cer:.4f}
- Test WER: {finetuned_wer:.4f}
- Test Ko-BERTScore (F1 평균): {finetuned_f1_avg:.4f}

[Improvement]
- CER 개선: {baseline_cer - finetuned_cer:.4f} ({((baseline_cer - finetuned_cer) / max(baseline_cer, 1e-9)) * 100:.2f}% 상대 개선)
- WER 개선: {baseline_wer - finetuned_wer:.4f} ({((baseline_wer - finetuned_wer) / max(baseline_wer, 1e-9)) * 100:.2f}% 상대 개선)
- Ko-BERTScore 개선: {finetuned_f1_avg - baseline_f1_avg:.4f}
"""

print(result_msg)
logging.info(result_msg)

# 모든 샘플 결과 저장
sample_log_path = os.path.join(os.path.dirname(__file__), "test_inference_samples.txt")
with open(sample_log_path, "w", encoding="utf-8") as f:
    f.write("=" * 100 + "\n")
    f.write("Whisper Test Inference Results - Baseline vs Fine-tuned (3 Epochs)\n")
    f.write("=" * 100 + "\n\n")
    
    for i in range(len(y_true)):
        f.write(f"[Sample {i+1}]\n")
        f.write(f"Ground Truth: {y_true[i]}\n")
        f.write(f"Baseline Pred: {y_pred_baseline[i]}\n")
        f.write(f"Fine-tuned Pred: {y_pred_finetuned[i]}\n")
        f.write(f"Baseline BERTScore F1: {baseline_bertscore['f1'][i]:.4f}\n")
        f.write(f"Fine-tuned BERTScore F1: {finetuned_bertscore['f1'][i]:.4f}\n")
        f.write(f"BERTScore 개선: {finetuned_bertscore['f1'][i] - baseline_bertscore['f1'][i]:+.4f}\n")
        f.write("-" * 100 + "\n")

logging.info(f"전체 {len(y_true)}개 샘플 결과 저장: {sample_log_path}")
print(f"\n✓ 전체 {len(y_true)}개 샘플 결과 저장: {sample_log_path}")
print("=" * 60)
