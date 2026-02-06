"""
standard_sample/034 폴더의 음성 데이터와 라벨을 전처리하여 저장하는 스크립트
"""

import os
import json
import shutil
from pathlib import Path
from tqdm import tqdm

# 경로 설정
SOURCE_DIR = "/root/capstone/data/standard_sample/034"
OUTPUT_BASE_DIR = "/root/capstone/processed_data/standard_sample_034"
AUDIO_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "audio")
LABEL_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, "labels")

def create_output_dirs():
    """출력 디렉토리 생성"""
    os.makedirs(AUDIO_OUTPUT_DIR, exist_ok=True)
    os.makedirs(LABEL_OUTPUT_DIR, exist_ok=True)
    print(f"출력 디렉토리 생성 완료:")
    print(f"  - Audio: {AUDIO_OUTPUT_DIR}")
    print(f"  - Label: {LABEL_OUTPUT_DIR}")

def get_file_list():
    """처리할 파일 목록 가져오기"""
    wav_files = sorted([f for f in os.listdir(SOURCE_DIR) if f.endswith('.wav')])
    return wav_files

def process_files(wav_files):
    """파일 전처리 및 저장"""
    processed_count = 0
    error_count = 0
    
    for wav_file in tqdm(wav_files, desc="전처리 중"):
        try:
            base_name = wav_file.replace('.wav', '')
            
            # 파일 경로
            wav_path = os.path.join(SOURCE_DIR, wav_file)
            txt_path = os.path.join(SOURCE_DIR, f"{base_name}.txt")
            json_path = os.path.join(SOURCE_DIR, f"{base_name}.json")
            
            # 파일 존재 확인
            if not os.path.exists(txt_path):
                print(f"\n경고: {txt_path} 파일이 없습니다.")
                error_count += 1
                continue
            
            if not os.path.exists(json_path):
                print(f"\n경고: {json_path} 파일이 없습니다.")
                error_count += 1
                continue
            
            # JSON 메타데이터 읽기
            with open(json_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            # 텍스트 라벨 읽기
            with open(txt_path, 'r', encoding='utf-8') as f:
                text_label = f.read().strip()
            
            # 음성 파일 복사
            output_wav_path = os.path.join(AUDIO_OUTPUT_DIR, wav_file)
            shutil.copy2(wav_path, output_wav_path)
            
            # 라벨 정보를 JSON 형태로 저장 (메타데이터 포함)
            label_data = {
                "audio_file": wav_file,
                "text": text_label,
                "metadata": metadata
            }
            
            output_label_path = os.path.join(LABEL_OUTPUT_DIR, f"{base_name}.json")
            with open(output_label_path, 'w', encoding='utf-8') as f:
                json.dump(label_data, f, ensure_ascii=False, indent=2)
            
            processed_count += 1
            
        except Exception as e:
            print(f"\n오류 발생 ({wav_file}): {str(e)}")
            error_count += 1
    
    return processed_count, error_count

def create_dataset_manifest():
    """데이터셋 전체 manifest 파일 생성"""
    manifest_path = os.path.join(OUTPUT_BASE_DIR, "manifest.json")
    
    label_files = sorted([f for f in os.listdir(LABEL_OUTPUT_DIR) if f.endswith('.json')])
    
    manifest_data = []
    for label_file in label_files:
        label_path = os.path.join(LABEL_OUTPUT_DIR, label_file)
        with open(label_path, 'r', encoding='utf-8') as f:
            label_data = json.load(f)
        
        manifest_data.append({
            "audio": os.path.join("audio", label_data["audio_file"]),
            "text": label_data["text"],
            "duration": label_data["metadata"].get("length", 0.0)
        })
    
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest_data, f, ensure_ascii=False, indent=2)
    
    print(f"\nManifest 파일 생성 완료: {manifest_path}")
    print(f"총 {len(manifest_data)}개 샘플")
    
    # 통계 정보
    total_duration = sum([item["duration"] for item in manifest_data])
    print(f"총 음성 길이: {total_duration:.2f}초 ({total_duration/60:.2f}분)")

def main():
    print("=" * 60)
    print("Standard Sample 034 데이터 전처리 시작")
    print("=" * 60)
    
    # 출력 디렉토리 생성
    create_output_dirs()
    
    # 파일 목록 가져오기
    wav_files = get_file_list()
    print(f"\n총 {len(wav_files)}개의 음성 파일 발견")
    
    # 파일 전처리
    processed_count, error_count = process_files(wav_files)
    
    print("\n" + "=" * 60)
    print(f"전처리 완료")
    print(f"  - 성공: {processed_count}개")
    print(f"  - 실패: {error_count}개")
    print("=" * 60)
    
    # Manifest 파일 생성
    create_dataset_manifest()
    
    print("\n모든 작업이 완료되었습니다!")

if __name__ == "__main__":
    main()
