#!/usr/bin/env python3
"""
학습 로그 파일을 파싱하여 eval_loss, eval_cer 추세를 그래프로 표시
"""

import re
import json
import matplotlib.pyplot as plt
import numpy as np

# 한글 폰트 설정
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def parse_log_file(log_path):
    """로그 파일에서 평가 메트릭 추출"""
    
    metrics_list = []
    
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            # eval_loss와 eval_cer를 포함하는 JSON 형식의 라인 찾기
            if 'eval_loss' in line and 'eval_cer' in line:
                # JSON 형식 부분만 추출
                match = re.search(r'\{[^}]*\'eval_loss\'[^}]*\}', line)
                if match:
                    try:
                        json_str = match.group(0)
                        # Python dict 형식을 JSON으로 변환
                        json_str = json_str.replace("'", '"')
                        data = json.loads(json_str)
                        
                        metrics_list.append({
                            'epoch': data.get('epoch', 0),
                            'eval_loss': data.get('eval_loss', 0),
                            'eval_cer': data.get('eval_cer', 0),
                            'step': len(metrics_list) + 1
                        })
                    except json.JSONDecodeError:
                        continue
    
    return metrics_list

def plot_metrics(metrics_list, output_path='/root/capstone/training_metrics.png'):
    """메트릭을 그래프로 시각화"""
    
    if not metrics_list:
        print("No metrics found in log file")
        return
    
    # 데이터 추출
    epochs = [m['epoch'] for m in metrics_list]
    eval_losses = [m['eval_loss'] for m in metrics_list]
    eval_cers = [m['eval_cer'] for m in metrics_list]
    steps = [m['step'] for m in metrics_list]
    
    # 두 개의 y축을 가진 그래프
    fig, ax1 = plt.subplots(figsize=(14, 6))
    
    # 첫 번째 y축 (eval_loss) - 파란색
    color = 'tab:blue'
    ax1.set_xlabel('Evaluation Step', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Eval Loss', color=color, fontsize=12, fontweight='bold')
    line1 = ax1.plot(steps, eval_losses, color=color, marker='o', linewidth=2, 
                     markersize=6, label='Eval Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)
    
    # 두 번째 y축 (eval_cer) - 주황색
    ax2 = ax1.twinx()
    color = 'tab:orange'
    ax2.set_ylabel('Eval CER (%)', color=color, fontsize=12, fontweight='bold')
    line2 = ax2.plot(steps, eval_cers, color=color, marker='s', linewidth=2, 
                     markersize=6, label='Eval CER')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # 제목
    fig.suptitle('Whisper Model Training Metrics Over Evaluation Steps', 
                 fontsize=14, fontweight='bold', y=0.98)
    
    # 범례
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', fontsize=11)
    
    # 레이아웃 조정
    fig.tight_layout()
    
    # 저장
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Graph saved to: {output_path}")
    
    # 통계 출력
    print("\n" + "="*60)
    print("Training Statistics")
    print("="*60)
    print(f"Total evaluation steps: {len(metrics_list)}")
    print(f"Eval Loss: {eval_losses[0]:.4f} -> {eval_losses[-1]:.4f}")
    print(f"Eval CER:  {eval_cers[0]:.2f}% -> {eval_cers[-1]:.2f}%")
    print(f"Best Eval Loss: {min(eval_losses):.4f} (step {eval_losses.index(min(eval_losses)) + 1})")
    print(f"Best Eval CER:  {min(eval_cers):.2f}% (step {eval_cers.index(min(eval_cers)) + 1})")
    print("="*60 + "\n")
    
    # 상세 데이터 출력
    print("Detailed Metrics by Step:")
    print("-" * 80)
    print(f"{'Step':<6} {'Epoch':<8} {'Eval Loss':<15} {'Eval CER (%)':<15}")
    print("-" * 80)
    for m in metrics_list:
        print(f"{m['step']:<6} {m['epoch']:<8.2f} {m['eval_loss']:<15.6f} {m['eval_cer']:<15.2f}")
    print("-" * 80)

def main():
    log_path = '/root/capstone/train_20260119_2.log'
    
    print(f"Parsing log file: {log_path}")
    metrics_list = parse_log_file(log_path)
    
    if metrics_list:
        print(f"Found {len(metrics_list)} evaluation records")
        plot_metrics(metrics_list)
    else:
        print("No evaluation metrics found in log file")

if __name__ == "__main__":
    main()
