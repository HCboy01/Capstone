#!/usr/bin/env python3
"""
데이터 전처리 스크립트
원본 음성 데이터와 라벨링 데이터를 dialect/standard로 분류하여 복사
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

# 경로 설정
AUDIO_BASE_PATH = Path("/root/capstone/data/139-1.중·노년층_한국어_방언_데이터_(강원도,_경상도)/01-1.정식개방데이터/Training/01.원천데이터")
LABEL_BASE_PATH = Path("/root/capstone/data/139-1.중·노년층_한국어_방언_데이터_(강원도,_경상도)/01-1.정식개방데이터/Training/02.라벨링데이터")
OUTPUT_BASE_PATH = Path("/root/capstone/processed_data")

# 출력 디렉토리 설정
WHISPER_DATA_PATH = OUTPUT_BASE_PATH / "whisper_data"  # dialect 데이터
LLM_DATA_PATH = OUTPUT_BASE_PATH / "llm_data"          # standard 데이터


def create_output_directories():
    """출력 디렉토리 생성"""
    for path in [WHISPER_DATA_PATH, LLM_DATA_PATH]:
        (path / "audio").mkdir(parents=True, exist_ok=True)
        (path / "labels").mkdir(parents=True, exist_ok=True)
    print(f"✓ 출력 디렉토리 생성 완료")


def load_label_file(label_path: Path) -> Dict:
    """라벨 JSON 파일 로드"""
    try:
        with open(label_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"  [ERROR] 라벨 파일 읽기 실패: {label_path.name} - {e}")
        return None


def extract_sentences(label_data: Dict) -> Tuple[str, str]:
    """
    transcription.sentences에서 dialect와 standard 텍스트 추출
    
    Returns:
        (dialect_text, standard_text)
    """
    if not label_data or 'transcription' not in label_data:
        return None, None
    
    transcription = label_data['transcription']
    
    # sentences 배열이 있으면 사용
    if 'sentences' in transcription and transcription['sentences']:
        sentences = transcription['sentences']
        
        # 모든 sentences의 dialect와 standard를 합침
        dialect_texts = []
        standard_texts = []
        
        for sentence in sentences:
            dialect = sentence.get('dialect', '')
            standard = sentence.get('standard', '')
            
            if dialect:
                dialect_texts.append(dialect)
            if standard:
                standard_texts.append(standard)
        
        # 공백으로 연결
        dialect_full = ' '.join(dialect_texts) if dialect_texts else None
        standard_full = ' '.join(standard_texts) if standard_texts else None
        
        return dialect_full, standard_full
    
    # sentences가 없으면 transcription 레벨의 dialect/standard 사용
    elif 'dialect' in transcription or 'standard' in transcription:
        dialect_text = transcription.get('dialect')
        standard_text = transcription.get('standard')
        return dialect_text, standard_text
    
    return None, None


def process_file_pair(audio_path: Path, label_path: Path, 
                      whisper_count: int, llm_count: int) -> Tuple[int, int]:
    """
    음성 파일과 라벨 파일 쌍을 처리
    
    Returns:
        (whisper_count, llm_count) 업데이트된 카운트
    """
    # 라벨 파일 로드
    label_data = load_label_file(label_path)
    if label_data is None:
        print(f"  [SKIP] 라벨 로드 실패: {label_path.name}")
        return whisper_count, llm_count
    
    # sentences에서 dialect와 standard 추출
    dialect_text, standard_text = extract_sentences(label_data)
    
    # 둘 다 없으면 스킵
    if not dialect_text and not standard_text:
        print(f"  [SKIP] 유효한 문장 없음: {label_path.name}")
        return whisper_count, llm_count
    
    file_basename = audio_path.stem
    
    # Dialect 데이터 처리
    if dialect_text:
        # 음성 파일 복사
        dest_audio = WHISPER_DATA_PATH / "audio" / audio_path.name
        shutil.copy2(audio_path, dest_audio)
        
        # dialect 텍스트만 txt 파일로 저장
        dest_label = WHISPER_DATA_PATH / "labels" / f"{audio_path.stem}.txt"
        with open(dest_label, 'w', encoding='utf-8') as f:
            f.write(dialect_text)
        
        whisper_count += 1
        print(f"  [DIALECT] {file_basename} → whisper_data")
        print(f"            방언: {dialect_text[:50]}..." if len(dialect_text) > 50 else f"            방언: {dialect_text}")
    
    # Standard 데이터 처리
    if standard_text:
        # 음성 파일 복사
        dest_audio = LLM_DATA_PATH / "audio" / audio_path.name
        shutil.copy2(audio_path, dest_audio)
        
        # standard 텍스트만 txt 파일로 저장
        dest_label = LLM_DATA_PATH / "labels" / f"{audio_path.stem}.txt"
        with open(dest_label, 'w', encoding='utf-8') as f:
            f.write(standard_text)
        
        llm_count += 1
        print(f"  [STANDARD] {file_basename} → llm_data")
        print(f"             표준어: {standard_text[:50]}..." if len(standard_text) > 50 else f"             표준어: {standard_text}")
    
    return whisper_count, llm_count


def process_directory(audio_dir: Path, label_dir: Path) -> Tuple[int, int]:
    """
    디렉토리 내의 모든 파일 처리
    
    Returns:
        (whisper_count, llm_count)
    """
    whisper_count = 0
    llm_count = 0
    skipped_count = 0
    
    # 모든 음성 파일 찾기
    audio_files = list(audio_dir.glob("*.wav"))
    print(f"\n처리 중: {audio_dir.name}")
    print(f"  총 {len(audio_files)}개 파일")
    
    for audio_path in audio_files:
        # 대응되는 라벨 파일 찾기
        label_path = label_dir / f"{audio_path.stem}.json"
        
        if not label_path.exists():
            print(f"  [SKIP] 라벨 없음: {audio_path.name}")
            skipped_count += 1
            continue
        
        # 파일 쌍 처리
        w_count, l_count = process_file_pair(audio_path, label_path, 
                                              whisper_count, llm_count)
        whisper_count = w_count
        llm_count = l_count
    
    if skipped_count > 0:
        print(f"  [INFO] 스킵된 파일: {skipped_count}개")
    
    return whisper_count, llm_count


def main():
    """메인 실행 함수"""
    print("="*60)
    print("데이터 전처리 시작")
    print("="*60)
    
    # 출력 디렉토리 생성
    create_output_directories()
    
    total_whisper = 0
    total_llm = 0
    
    # 모든 하위 디렉토리 처리
    subdirs = ["01", "02", "03"]
    
    for subdir in subdirs:
        audio_dir = AUDIO_BASE_PATH / subdir
        label_dir = LABEL_BASE_PATH / subdir
        
        if not audio_dir.exists() or not label_dir.exists():
            print(f"\n[SKIP] 디렉토리 없음: {subdir}")
            continue
        
        w_count, l_count = process_directory(audio_dir, label_dir)
        total_whisper += w_count
        total_llm += l_count
    
    # 결과 출력
    print("\n" + "="*60)
    print("전처리 완료")
    print("="*60)
    print(f"Whisper 데이터 (dialect):  {total_whisper}개")
    print(f"LLM 데이터 (standard):      {total_llm}개")
    print(f"\n출력 경로:")
    print(f"  - Whisper: {WHISPER_DATA_PATH}")
    print(f"  - LLM:     {LLM_DATA_PATH}")
    print("="*60)


if __name__ == "__main__":
    main()
