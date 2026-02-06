from huggingface_hub import snapshot_download

# 모델 저장 경로
save_dir = "/root/capstone/models/lm/EXAONE-3.0-7.8B-Instruct"

# 모델 다운로드
snapshot_download(
    repo_id="LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct",
    local_dir=save_dir,
    local_dir_use_symlinks=False
)
print(f"모델이 {save_dir}에 다운로드되었습니다.")