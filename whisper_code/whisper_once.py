#!/usr/bin/env python3
"""
Whisper 통합 파이프라인
- preprocess : 전처리(샤드 저장)
- train      : 학습
- all        : 전처리 후 학습

실행 예시:
  python3 whisper_pipeline.py --mode preprocess
  python3 whisper_pipeline.py --mode train
  python3 whisper_pipeline.py --mode all

nohup:
  nohup python3 whisper_pipeline.py --mode preprocess > preprocess.log 2>&1 &
  nohup python3 whisper_pipeline.py --mode train > train.log 2>&1 &
"""

import os
import gc
import glob
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, Set, Optional, List
from dataclasses import dataclass

import numpy as np
import librosa
import torch
import evaluate
from datasets import Dataset, load_from_disk, concatenate_datasets
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback,
    set_seed,
)
from peft import LoraConfig, get_peft_model


# =========================================================
# ======================== CONFIG =========================
# =========================================================

# ---------- Paths ----------
MODEL_PATH = "/root/capstone/models/stt/whisper-large-v3"
DATA_PATH = "/root/capstone/processed_data/whisper_data"
LONG_AUDIO_LIST_PATH = "/root/capstone/long_audio_list.txt"

CACHE_DIR = "/root/capstone/.cache/whisper_datasets"
TRAIN_SHARDS_DIR = os.path.join(CACHE_DIR, "train_shards")
EVAL_SHARDS_DIR = os.path.join(CACHE_DIR, "eval_shards")
MERGED_TRAIN_DIR = os.path.join(CACHE_DIR, "train_dataset")
MERGED_EVAL_DIR = os.path.join(CACHE_DIR, "eval_dataset")

OUTPUT_DIR = "/root/capstone/whisper_lora_output"

# ---------- Preprocess ----------
SPLIT_RATIO = 0.9
SEED = 42
SHARD_SIZE = 200
FEATURE_DTYPE = np.float16
SAVE_MERGED_DATASET = True

# ---------- LoRA ----------
LORA_CONFIG = {
    "r": 32,
    "lora_alpha": 64,
    "target_modules": ["q_proj", "v_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
}

# ---------- Training ----------
TRAINING_CONFIG = {
    "output_dir": OUTPUT_DIR,

    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 8,
    "gradient_accumulation_steps": 2,

    "learning_rate": 5e-5,
    "warmup_steps": 500,
    "num_train_epochs": 2,

    "evaluation_strategy": "steps",
    "eval_steps": 1000,

    "save_strategy": "steps",
    "save_steps": 1000,
    "save_total_limit": 3,

    "logging_steps": 50,
    "fp16": True,

    "gradient_checkpointing": False,

    "predict_with_generate": True,
    "generation_max_length": 225,

    "load_best_model_at_end": True,
    "metric_for_best_model": "cer",
    "greater_is_better": False,

    "report_to": ["tensorboard"],
    "seed": 42,
    "data_seed": 42,

    "dataloader_num_workers": 0,
    "dataloader_pin_memory": False,
    "remove_unused_columns": False,
}

# =========================================================
# ===================== PREPROCESS ========================
# =========================================================

def load_long_audio_set(path: str) -> Set[str]:
    long_set = set()
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    long_set.add(line.split()[0])
    print(f"[INFO] long audio list: {len(long_set)}")
    return long_set


def load_dataset_from_directory(data_path: str) -> Tuple[Dataset, Dataset]:
    audio_dir = Path(data_path) / "audio"
    label_dir = Path(data_path) / "labels"

    audio_files = sorted(audio_dir.glob("*.wav"))
    long_audio_set = load_long_audio_set(LONG_AUDIO_LIST_PATH)

    data = []
    for audio_file in audio_files:
        if audio_file.name in long_audio_set:
            continue

        label_file = label_dir / f"{audio_file.stem}.txt"
        if not label_file.exists():
            continue

        text = label_file.read_text(encoding="utf-8").strip()
        if not text:
            continue

        data.append({"audio_path": str(audio_file), "sentence": text})

    dataset = Dataset.from_list(data)
    split = dataset.train_test_split(train_size=SPLIT_RATIO, seed=SEED)
    return split["train"], split["test"]


def prepare_example(example: Dict[str, Any], processor: WhisperProcessor):
    try:
        audio, _ = librosa.load(example["audio_path"], sr=16000, duration=30.0)
        if len(audio) < 8000:
            return None

        feats = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
        feats = np.asarray(feats, dtype=FEATURE_DTYPE)

        labels = processor.tokenizer(example["sentence"], max_length=448, truncation=True).input_ids
        return {"input_features": feats, "labels": labels}
    except:
        return None


def save_shards(dataset: Dataset, processor, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    shard_id = 0

    for i in range(0, len(dataset), SHARD_SIZE):
        rows = []
        for j in range(i, min(i + SHARD_SIZE, len(dataset))):
            r = prepare_example(dataset[j], processor)
            if r is not None:
                rows.append(r)

        if rows:
            Dataset.from_list(rows).save_to_disk(os.path.join(out_dir, f"shard_{shard_id:05d}"))
        shard_id += 1
        del rows
        gc.collect()


# =========================================================
# ======================= TRAIN ===========================
# =========================================================

def load_dataset_maybe_sharded(merged_path: str, shard_path: str):
    if os.path.exists(os.path.join(merged_path, "dataset_info.json")):
        return load_from_disk(merged_path)

    shard_paths = sorted(glob.glob(os.path.join(shard_path, "shard_*")))
    if not shard_paths:
        raise RuntimeError("전처리 데이터셋 없음")

    return concatenate_datasets([load_from_disk(p) for p in shard_paths])


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features):
        feats = [torch.tensor(f["input_features"], dtype=torch.float32) for f in features]
        batch = {"input_features": torch.stack(feats)}

        labels = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(labels, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def compute_metrics(pred, processor, metric):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    cer = 100.0 * metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer}


def run_train():
    print("\n========== TRAIN ==========")
    set_seed(TRAINING_CONFIG["seed"])

    processor = WhisperProcessor.from_pretrained(MODEL_PATH, language="Korean", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH, device_map="auto")

    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
    model.config.use_cache = not TRAINING_CONFIG["gradient_checkpointing"]

    for p in model.parameters():
        p.requires_grad = False

    model = get_peft_model(model, LoraConfig(**LORA_CONFIG))
    model.print_trainable_parameters()

    train_ds = load_dataset_maybe_sharded(MERGED_TRAIN_DIR, TRAIN_SHARDS_DIR)
    eval_ds = load_dataset_maybe_sharded(MERGED_EVAL_DIR, EVAL_SHARDS_DIR)

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(**TRAINING_CONFIG),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor),
        compute_metrics=lambda p: compute_metrics(p, processor, evaluate.load("cer")),
        tokenizer=processor,
        callbacks=[EarlyStoppingCallback(3, 0.01)],
    )

    trainer.train()
    final_dir = os.path.join(OUTPUT_DIR, "final_model")
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)
    print("모델 저장:", final_dir)


# =========================================================
# ======================== MAIN ===========================
# =========================================================

def run_preprocess():
    print("\n========== PREPROCESS ==========")
    set_seed(SEED)

    processor = WhisperProcessor.from_pretrained(MODEL_PATH, language="Korean", task="transcribe")
    train_raw, eval_raw = load_dataset_from_directory(DATA_PATH)

    print(">> Train preprocess")
    save_shards(train_raw, processor, TRAIN_SHARDS_DIR)

    print(">> Eval preprocess")
    save_shards(eval_raw, processor, EVAL_SHARDS_DIR)

    if SAVE_MERGED_DATASET:
        print(">> Merge shards")
        train = concatenate_datasets([load_from_disk(p) for p in sorted(glob.glob(TRAIN_SHARDS_DIR + "/shard_*"))])
        evals = concatenate_datasets([load_from_disk(p) for p in sorted(glob.glob(EVAL_SHARDS_DIR + "/shard_*"))])
        train.save_to_disk(MERGED_TRAIN_DIR)
        evals.save_to_disk(MERGED_EVAL_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["preprocess", "train", "all"], required=True)
    args = parser.parse_args()

    if args.mode == "preprocess":
        run_preprocess()
    elif args.mode == "train":
        run_train()
    elif args.mode == "all":
        run_preprocess()
        run_train()


if __name__ == "__main__":
    main()
