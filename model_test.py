"""
Llama-VARCO-8B-Instruct 모델 테스트 스크립트
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_model(model_path: str = "models/lm/Llama-VARCO-8B-Instruct"):
    print(f"모델 로딩 중: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    print("모델 로딩 완료!")
    return model, tokenizer


def build_chat_prompt(tokenizer, user_text: str):
    """
    Llama-3.x instruct 모델이 기대하는 chat template을 적용
    """
    messages = [
        {
            "role": "system",
            "content": "불필요한 설명은 쓰지 마세요."
        },
        {
            "role": "user",
            "content": user_text
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    return prompt


def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.2,
    top_p: float = 0.8,
):
    inputs = build_chat_prompt(tokenizer, prompt).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=False)

    # assistant 헤더 기준으로 자르기
    if "<|start_header_id|>assistant<|end_header_id|>" in text:
        text = text.split("<|start_header_id|>assistant<|end_header_id|>")[-1]

    # eot / special token 제거
    for tok in ["<|eot_id|>", "<|end_of_text|>", "</s>"]:
        text = text.replace(tok, "")

    text = text.strip()
    return text


def main():
    model, tokenizer = load_model()

    test_prompts = [
        "다음 문장의 맞춤법을 올바른 경상도 방언으로 교정해줘: 밥 묵었나? 자나끼나 내는 너 걱정 뿐이데이",
    ]

    print("\n" + "="*80)
    print("Llama-VARCO-8B-Instruct 모델 테스트 시작")
    print("="*80 + "\n")

    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n[테스트 {i}]")
        print(f"프롬프트: {prompt}")
        print("-" * 80)

        response = generate_response(model, tokenizer, prompt)

        print(f"응답: {response}")
        print("="*80)

    print("\n테스트 완료!")


if __name__ == "__main__":
    main()
