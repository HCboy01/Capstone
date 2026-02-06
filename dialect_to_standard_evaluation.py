#!/usr/bin/env python3
"""
방언-표준어 변환 평가 스크립트
EXAONE 모델을 사용하여 방언을 표준어로 변환하고 성능 평가
"""

import os
import random
import shutil
from pathlib import Path
from typing import List, Tuple, Dict
import json
from tqdm import tqdm
import numpy as np

# 평가 지표
import jiwer
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def setup_directories():
    """평가용 디렉토리 생성"""
    base_dir = Path("/root/capstone/evaluation_data")
    dialect_dir = base_dir / "dialect"
    standard_dir = base_dir / "standard"
    results_dir = base_dir / "results"

    for d in [dialect_dir, standard_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    return base_dir, dialect_dir, standard_dir, results_dir


def sample_files(source_dir: Path, n_samples: int = 100) -> List[str]:
    """파일 샘플링"""
    print(f"파일 목록 가져오는 중...")
    all_files = list(source_dir.glob("*.txt"))
    print(f"전체 파일 수: {len(all_files)}")

    if len(all_files) < n_samples:
        print(f"경고: 요청한 샘플 수({n_samples})보다 파일이 적습니다. 전체 파일 사용")
        n_samples = len(all_files)

    sampled = random.sample(all_files, n_samples)
    return [f.name for f in sampled]


def copy_sampled_files(filenames: List[str],
                       src_dialect: Path,
                       src_standard: Path,
                       dst_dialect: Path,
                       dst_standard: Path):
    """샘플링된 파일 복사"""
    print(f"\n{len(filenames)}개 파일 복사 중...")
    for fname in tqdm(filenames):
        shutil.copy(src_dialect / fname, dst_dialect / fname)
        shutil.copy(src_standard / fname, dst_standard / fname)


def load_exaone_model(model_path: str):
    """EXAONE 모델 로드"""
    print(f"\nEXAONE 모델 로드 중: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    print("모델 로드 완료")
    return tokenizer, model


def create_conversion_prompt(dialect_text: str) -> str:
    """방언-표준어 변환 프롬프트 생성"""
    prompt = f"""다음 방언 문장을 표준어로 변환해주세요.
방언의 의미를 정확히 전달하되, 표준어 문법과 어휘를 사용해주세요.
문장 부호나 불필요한 설명 없이 변환된 표준어 문장만 출력해주세요.

방언: {dialect_text}
표준어:"""
    return prompt


def convert_dialect_to_standard(dialect_text: str,
                                tokenizer,
                                model,
                                max_new_tokens: int = 256) -> str:
    """방언을 표준어로 변환"""
    prompt = create_conversion_prompt(dialect_text)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 프롬프트 부분 제거하고 생성된 텍스트만 추출
    if "표준어:" in generated_text:
        converted = generated_text.split("표준어:")[-1].strip()
    else:
        converted = generated_text[len(prompt):].strip()

    # 첫 번째 줄만 추출 (추가 설명 제거)
    converted = converted.split('\n')[0].strip()

    return converted


def calculate_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate 계산"""
    return jiwer.cer(reference, hypothesis)


def calculate_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate 계산"""
    # 한국어는 공백으로 단어를 구분
    return jiwer.wer(reference, hypothesis)


def calculate_rouge(reference: str, hypothesis: str) -> Dict[str, float]:
    """ROUGE 점수 계산"""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    scores = scorer.score(reference, hypothesis)

    return {
        'rouge1': scores['rouge1'].fmeasure,
        'rouge2': scores['rouge2'].fmeasure,
        'rougeL': scores['rougeL'].fmeasure
    }


def calculate_bert_score(references: List[str], hypotheses: List[str]) -> Dict[str, float]:
    """BERTScore 계산 (배치 처리)"""
    print("\nKoBERTScore 계산 중...")
    P, R, F1 = bert_score(
        hypotheses,
        references,
        lang="ko",
        verbose=True,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    return {
        'precision': P.mean().item(),
        'recall': R.mean().item(),
        'f1': F1.mean().item()
    }


def main():
    # 랜덤 시드 설정
    random.seed(42)

    # 1. 디렉토리 설정
    print("=" * 60)
    print("방언-표준어 변환 평가 시작")
    print("=" * 60)

    base_dir, dialect_dir, standard_dir, results_dir = setup_directories()

    # 2. 파일 샘플링 및 복사
    src_dialect = Path("/root/capstone/processed_data/whisper_data/labels")
    src_standard = Path("/root/capstone/processed_data/llm_data/labels")

    sampled_files = sample_files(src_dialect, n_samples=100)
    copy_sampled_files(sampled_files, src_dialect, src_standard, dialect_dir, standard_dir)

    # 3. EXAONE 모델 로드
    model_path = "/root/capstone/models/lm/EXAONE-3.0-7.8B-Instruct"
    tokenizer, model = load_exaone_model(model_path)

    # 4. 방언을 표준어로 변환
    print(f"\n방언 -> 표준어 변환 중...")

    all_dialects = []
    all_references = []
    all_predictions = []

    for fname in tqdm(sampled_files):
        # 방언 읽기
        with open(dialect_dir / fname, 'r', encoding='utf-8') as f:
            dialect_text = f.read().strip()

        # 실제 표준어 읽기 (참조)
        with open(standard_dir / fname, 'r', encoding='utf-8') as f:
            standard_text = f.read().strip()

        # 모델로 변환
        predicted = convert_dialect_to_standard(dialect_text, tokenizer, model)

        all_dialects.append(dialect_text)
        all_references.append(standard_text)
        all_predictions.append(predicted)

        # 중간 결과 저장
        with open(results_dir / fname.replace('.txt', '_result.json'), 'w', encoding='utf-8') as f:
            json.dump({
                'filename': fname,
                'dialect': dialect_text,
                'reference_standard': standard_text,
                'predicted_standard': predicted
            }, f, ensure_ascii=False, indent=2)

    # 5. 평가 지표 계산
    print(f"\n평가 지표 계산 중...")

    cer_scores = []
    wer_scores = []
    rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}

    for ref, pred in zip(all_references, all_predictions):
        # CER, WER
        cer_scores.append(calculate_cer(ref, pred))
        wer_scores.append(calculate_wer(ref, pred))

        # ROUGE
        rouge = calculate_rouge(ref, pred)
        rouge_scores['rouge1'].append(rouge['rouge1'])
        rouge_scores['rouge2'].append(rouge['rouge2'])
        rouge_scores['rougeL'].append(rouge['rougeL'])

    # BERTScore (배치 처리)
    bert_scores = calculate_bert_score(all_references, all_predictions)

    # 6. 결과 정리
    results = {
        'n_samples': len(sampled_files),
        'model': model_path,
        'metrics': {
            'CER': {
                'mean': float(np.mean(cer_scores)),
                'std': float(np.std(cer_scores)),
                'min': float(np.min(cer_scores)),
                'max': float(np.max(cer_scores))
            },
            'WER': {
                'mean': float(np.mean(wer_scores)),
                'std': float(np.std(wer_scores)),
                'min': float(np.min(wer_scores)),
                'max': float(np.max(wer_scores))
            },
            'ROUGE-1': {
                'mean': float(np.mean(rouge_scores['rouge1'])),
                'std': float(np.std(rouge_scores['rouge1']))
            },
            'ROUGE-2': {
                'mean': float(np.mean(rouge_scores['rouge2'])),
                'std': float(np.std(rouge_scores['rouge2']))
            },
            'ROUGE-L': {
                'mean': float(np.mean(rouge_scores['rougeL'])),
                'std': float(np.std(rouge_scores['rougeL']))
            },
            'KoBERTScore': bert_scores
        }
    }

    # 결과 저장
    results_file = results_dir / 'evaluation_results.json'
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 7. 결과 출력
    print("\n" + "=" * 60)
    print("평가 결과")
    print("=" * 60)
    print(f"\n샘플 수: {results['n_samples']}")
    print(f"\n[오류율 지표 - 낮을수록 좋음]")
    print(f"CER (Character Error Rate): {results['metrics']['CER']['mean']:.4f} ± {results['metrics']['CER']['std']:.4f}")
    print(f"WER (Word Error Rate):      {results['metrics']['WER']['mean']:.4f} ± {results['metrics']['WER']['std']:.4f}")

    print(f"\n[유사도 지표 - 높을수록 좋음]")
    print(f"ROUGE-1: {results['metrics']['ROUGE-1']['mean']:.4f} ± {results['metrics']['ROUGE-1']['std']:.4f}")
    print(f"ROUGE-2: {results['metrics']['ROUGE-2']['mean']:.4f} ± {results['metrics']['ROUGE-2']['std']:.4f}")
    print(f"ROUGE-L: {results['metrics']['ROUGE-L']['mean']:.4f} ± {results['metrics']['ROUGE-L']['std']:.4f}")

    print(f"\nKoBERTScore:")
    print(f"  Precision: {results['metrics']['KoBERTScore']['precision']:.4f}")
    print(f"  Recall:    {results['metrics']['KoBERTScore']['recall']:.4f}")
    print(f"  F1:        {results['metrics']['KoBERTScore']['f1']:.4f}")

    print(f"\n결과 저장 위치: {results_dir}")
    print("=" * 60)

    # 예시 출력 (처음 3개)
    print("\n변환 예시 (처음 3개):")
    print("-" * 60)
    for i in range(min(3, len(all_dialects))):
        print(f"\n[예시 {i+1}]")
        print(f"방언:     {all_dialects[i]}")
        print(f"참조:     {all_references[i]}")
        print(f"변환결과: {all_predictions[i]}")
        print(f"CER: {cer_scores[i]:.4f}, WER: {wer_scores[i]:.4f}")


if __name__ == "__main__":
    main()
