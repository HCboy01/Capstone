import os
from pathlib import Path
import librosa
import numpy as np

AUDIO_DIR = Path("/root/capstone/processed_data/whisper_data/audio")
THRESHOLD = 30.0  # seconds

durations = []
long_files = []

wav_files = list(AUDIO_DIR.glob("*.wav"))
print(f"총 wav 파일 수: {len(wav_files)}")

for i, wav_path in enumerate(wav_files, 1):
    try:
        y, sr = librosa.load(wav_path, sr=None)
        dur = librosa.get_duration(y=y, sr=sr)
        durations.append(dur)

        if dur >= THRESHOLD:
            long_files.append((wav_path.name, dur))

    except Exception as e:
        print(f"[ERROR] {wav_path.name}: {e}")

    if i % 1000 == 0:
        print(f"{i}개 처리 중...")

print("\n" + "="*50)
print(f"전체 파일 수: {len(wav_files)}")
print(f"30초 이상 파일 수: {len(long_files)}")
print(f"30초 미만 파일 수: {len(wav_files) - len(long_files)}")

if durations:
    print(f"평균 길이: {np.mean(durations):.2f} 초")
    print(f"최장 길이: {np.max(durations):.2f} 초")

print("="*50)

# 30초 이상 파일 일부 출력
print("\n[30초 이상 파일 예시 20개]")
for name, dur in long_files[:20]:
    print(f"{name} : {dur:.2f} sec")

# 필요하면 파일로 저장
with open("long_audio_list.txt", "w") as f:
    for name, dur in long_files:
        f.write(f"{name}\t{dur:.2f}\n")

print("\n→ long_audio_list.txt 저장 완료")
