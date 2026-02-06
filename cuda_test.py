"""CUDA 환경 테스트 스크립트

PyTorch CUDA 사용 가능 여부, GPU 정보, 메모리 상태 등을 확인합니다.
"""

import sys


def check_cuda_availability():
    """CUDA 사용 가능 여부를 확인합니다."""
    try:
        import torch
    except ImportError:
        print("❌ PyTorch가 설치되어 있지 않습니다.")
        print("설치 명령: pip install torch")
        return False
    
    print("="*80)
    print("CUDA 환경 테스트")
    print("="*80)
    
    # PyTorch 버전
    print(f"\n📦 PyTorch 버전: {torch.__version__}")
    
    # CUDA 사용 가능 여부
    cuda_available = torch.cuda.is_available()
    print(f"\n🔧 CUDA 사용 가능: {cuda_available}")
    
    if not cuda_available:
        print("\n❌ CUDA를 사용할 수 없습니다.")
        print("   - NVIDIA GPU가 설치되어 있는지 확인하세요.")
        print("   - CUDA 드라이버가 설치되어 있는지 확인하세요.")
        print("   - PyTorch CUDA 버전이 설치되어 있는지 확인하세요.")
        return False
    
    # CUDA 버전
    print(f"   CUDA 버전: {torch.version.cuda}")
    
    # cuDNN 버전
    if torch.backends.cudnn.is_available():
        print(f"   cuDNN 버전: {torch.backends.cudnn.version()}")
        print(f"   cuDNN 활성화: {torch.backends.cudnn.enabled}")
    
    return True


def print_gpu_info():
    """GPU 정보를 출력합니다."""
    import torch
    
    if not torch.cuda.is_available():
        return
    
    print("\n" + "="*80)
    print("GPU 정보")
    print("="*80)
    
    # GPU 개수
    gpu_count = torch.cuda.device_count()
    print(f"\n🎮 사용 가능한 GPU 개수: {gpu_count}")
    
    # 각 GPU 정보
    for i in range(gpu_count):
        print(f"\n[GPU {i}]")
        print(f"   이름: {torch.cuda.get_device_name(i)}")
        
        # 메모리 정보 (GB 단위)
        total_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"   총 메모리: {total_memory:.2f} GB")
        
        # 현재 메모리 사용량
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        print(f"   할당된 메모리: {allocated:.2f} GB")
        print(f"   예약된 메모리: {reserved:.2f} GB")
        print(f"   사용 가능 메모리: {total_memory - reserved:.2f} GB")
        
        # GPU 속성
        props = torch.cuda.get_device_properties(i)
        print(f"   Compute Capability: {props.major}.{props.minor}")
        print(f"   멀티프로세서 개수: {props.multi_processor_count}")


def test_cuda_operations():
    """간단한 CUDA 연산을 테스트합니다."""
    import torch
    import time
    
    if not torch.cuda.is_available():
        return
    
    print("\n" + "="*80)
    print("CUDA 연산 테스트")
    print("="*80)
    
    # 테스트 크기
    size = 10000
    
    # CPU 텐서 생성 및 연산
    print(f"\n🖥️  CPU 연산 테스트 (크기: {size}x{size})")
    cpu_a = torch.randn(size, size)
    cpu_b = torch.randn(size, size)
    
    start_time = time.time()
    cpu_c = torch.matmul(cpu_a, cpu_b)
    cpu_time = time.time() - start_time
    print(f"   실행 시간: {cpu_time:.4f}초")
    
    # GPU 텐서 생성 및 연산
    print(f"\n🎮 GPU 연산 테스트 (크기: {size}x{size})")
    gpu_a = torch.randn(size, size, device='cuda')
    gpu_b = torch.randn(size, size, device='cuda')
    
    # GPU 워밍업
    _ = torch.matmul(gpu_a, gpu_b)
    torch.cuda.synchronize()
    
    start_time = time.time()
    gpu_c = torch.matmul(gpu_a, gpu_b)
    torch.cuda.synchronize()
    gpu_time = time.time() - start_time
    print(f"   실행 시간: {gpu_time:.4f}초")
    
    # 속도 향상
    speedup = cpu_time / gpu_time
    print(f"\n⚡ GPU 가속: {speedup:.2f}x 빠름")
    
    # 결과 검증
    gpu_c_cpu = gpu_c.cpu()
    max_diff = torch.max(torch.abs(cpu_c - gpu_c_cpu)).item()
    print(f"   결과 차이 (최대): {max_diff:.2e}")
    
    # 메모리 정리
    del cpu_a, cpu_b, cpu_c, gpu_a, gpu_b, gpu_c
    torch.cuda.empty_cache()


def test_tensor_transfer():
    """CPU-GPU 간 텐서 전송을 테스트합니다."""
    import torch
    import time
    
    if not torch.cuda.is_available():
        return
    
    print("\n" + "="*80)
    print("CPU ↔ GPU 데이터 전송 테스트")
    print("="*80)
    
    size = 10000
    
    # CPU에서 GPU로 전송
    cpu_tensor = torch.randn(size, size)
    start_time = time.time()
    gpu_tensor = cpu_tensor.to('cuda')
    torch.cuda.synchronize()
    transfer_time = time.time() - start_time
    print(f"\n📤 CPU → GPU 전송 ({size}x{size}): {transfer_time:.4f}초")
    
    # GPU에서 CPU로 전송
    start_time = time.time()
    cpu_tensor_back = gpu_tensor.to('cpu')
    torch.cuda.synchronize()
    transfer_time = time.time() - start_time
    print(f"📥 GPU → CPU 전송 ({size}x{size}): {transfer_time:.4f}초")
    
    # 메모리 정리
    del cpu_tensor, gpu_tensor, cpu_tensor_back
    torch.cuda.empty_cache()


def main():
    """메인 실행 함수"""
    
    # CUDA 사용 가능 여부 확인
    if not check_cuda_availability():
        sys.exit(1)
    
    # GPU 정보 출력
    print_gpu_info()
    
    # CUDA 연산 테스트
    test_cuda_operations()
    
    # 텐서 전송 테스트
    test_tensor_transfer()
    
    print("\n" + "="*80)
    print("✅ 모든 테스트 완료!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
