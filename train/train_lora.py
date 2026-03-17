# train/train_lora.py  [v2 — fixed label masking via token search]
import sys, os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from transformers import TrainingArguments, Trainer
from src.model import load_base_model, TORCH_DTYPE


# ── Constants ─────────────────────────────────────────────────────────────────

DATA_DIR   = Path("data/physbench_augmented")
CHECKPOINT = Path("checkpoints/paligemma_lora")
CHECKPOINT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 1
GRAD_ACCUM = 16
LR         = 2e-4
EPOCHS     = 3

# Max token budget for the full sequence (prompt + explanation target).
# PaliGemma-3B: 256 image tokens + ~600 prompt tokens + ~100 target tokens.
# 1024 is a safe ceiling that fits in 40GB VRAM with grad checkpointing.
MAX_SEQ_LEN = 2048


# ── Dataset ───────────────────────────────────────────────────────────────────

class PhysBenchDataset(Dataset):
    def __init__(self, json_path: str, processor, split: str = "train"):
        with open(json_path) as f:
            self.examples = json.load(f)
        self.processor = processor
        self.split     = split

        # image_file is an absolute path saved by data_prep.py — use directly
        self.examples = [
            ex for ex in self.examples
            if Path(ex["image_file"]).exists()
        ]
        print(f"  [Dataset] {split}: {len(self.examples)} examples with images")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex     = self.examples[idx]
        image  = Image.open(ex["image_file"]).convert("RGB")
        prompt = ex["augmented_prompt"]

        # ── Build explanation target ───────────────────────────────────────
        # Train on structured free-form explanation, not just a single letter.
        # Uses the "explanation" field added by data_prep.py (from ScienceQA
        # solution field). Falls back to answer text only if no solution exists.
        answer      = ex.get("answer") or ""
        explanation = ex.get("explanation", "").strip()
        choice_text = ex.get("choices", {}).get(answer, answer)

        if explanation:
            target = (
                f"PREDICTION: {choice_text}\n"
                f"CONFIDENCE: 0.9\n"
                f"REASONING: {explanation}"
            )
        else:
            target = f"PREDICTION: {choice_text}\nCONFIDENCE: 0.9"

        # ── Encode full sequence: <image> prompt + target ──────────────────
        # Prepend <image> explicitly to silence the processor warning and
        # ensure consistent token placement across all calls.
        full_text = f"<image> {prompt}\n{target}"
        encoding  = self.processor(
            images         = image,
            text           = full_text,
            return_tensors = "pt",
            truncation     = True,
            max_length     = MAX_SEQ_LEN,
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}

        # ── Find prompt boundary by searching for target token sequence ────
        #
        # WHY NOT dual-encode: encoding prompt separately (even with a dummy
        # image) gives a different token count than encoding the full sequence,
        # because the processor adjusts BOS/EOS placement contextually.
        # The previous version caused train_loss=0 (all labels masked to -100).
        #
        # CORRECT APPROACH: tokenize only the target string (no image, no
        # special tokens), then search for that exact token subsequence inside
        # the full input_ids from the right. Everything before the match is
        # masked (-100); the target tokens carry the loss.
        target_ids = self.processor.tokenizer(
            target,
            add_special_tokens = False,
            return_tensors     = "pt",
        )["input_ids"].squeeze(0)

        input_ids  = item["input_ids"]
        labels     = torch.full_like(input_ids, -100)
        target_len = target_ids.shape[0]
        seq_len    = input_ids.shape[0]
        found      = False

        # Search from the right — target is always at the tail of the sequence
        for start in range(seq_len - target_len, -1, -1):
            if torch.equal(input_ids[start : start + target_len], target_ids):
                labels[start : start + target_len] = input_ids[start : start + target_len]
                found = True
                break

        if not found:
            # Target was truncated out — prompt too long for this example.
            # Loss will be zero; won't corrupt training but wastes a step.
            # Fix: re-run data_prep.py with trimmed KG facts (Step 2).
            print(f"  [Dataset] WARNING: target tokens not found in window for "
                  f"example {idx} (prompt too long after truncation). "
                  f"Skipping supervision for this example.")

        item["labels"] = labels
        return item


# ── Data Collator ─────────────────────────────────────────────────────────────

def collate_fn(batch: list, pad_token_id: int) -> dict:
    """
    Pad variable-length sequences in a batch to the same length.
    Labels are padded with -100 so padding positions never contribute to loss.
    pixel_values do not need padding — all images are resized to 448x448
    by the PaliGemma processor, so they are always the same shape.
    """
    max_len = max(item["input_ids"].shape[0] for item in batch)

    input_ids_list      = []
    attention_mask_list = []
    labels_list         = []
    token_type_ids_list = []
    pixel_values_list   = []

    for item in batch:
        seq_len = item["input_ids"].shape[0]
        pad_len = max_len - seq_len

        input_ids_list.append(
            F.pad(item["input_ids"], (0, pad_len), value=pad_token_id)
        )
        attention_mask_list.append(
            F.pad(item["attention_mask"], (0, pad_len), value=0)
        )
        labels_list.append(
            F.pad(item["labels"], (0, pad_len), value=-100)
        )

        if "token_type_ids" in item:
            token_type_ids_list.append(
                F.pad(item["token_type_ids"], (0, pad_len), value=0)
            )

        if "pixel_values" in item:
            pixel_values_list.append(item["pixel_values"])

    out = {
        "input_ids":      torch.stack(input_ids_list),
        "attention_mask": torch.stack(attention_mask_list),
        "labels":         torch.stack(labels_list),
    }
    if token_type_ids_list:
        out["token_type_ids"] = torch.stack(token_type_ids_list)
    if pixel_values_list:
        out["pixel_values"] = torch.stack(pixel_values_list)
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading model...")
    model, processor = load_base_model(freeze_vision=True)

    train_dataset = PhysBenchDataset(DATA_DIR / "train.json", processor, "train")
    val_dataset   = PhysBenchDataset(DATA_DIR / "val.json",   processor, "val")

    pad_token_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    collator     = lambda batch: collate_fn(batch, pad_token_id)

    # Smoke test guard — remove max_steps (or keep SMOKE_TEST env var check)
    # for real SOL runs. Never hardcode max_steps=2 in production.
    smoke = os.getenv("SMOKE_TEST", "0") == "1"

    training_args = TrainingArguments(
        output_dir                  = str(CHECKPOINT),
        num_train_epochs            = EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
        gradient_accumulation_steps = GRAD_ACCUM,
        learning_rate               = LR,
        warmup_steps                = 150,
        lr_scheduler_type           = "cosine",
        bf16                        = torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16                        = False,
        gradient_checkpointing      = True,
        eval_strategy               = "steps",
        eval_steps                  = 50,
        save_strategy               = "steps",
        save_steps                  = 50,
        save_total_limit            = 3,
        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_loss",
        logging_steps               = 10,
        report_to                   = "wandb",
        # FIX BUG 6: use 4 workers on SOL (set via env var), 0 locally.
        dataloader_num_workers      = int(os.getenv("DATALOADER_WORKERS", "0")),
        dataloader_pin_memory       = False,
        remove_unused_columns       = False,
        # FIX BUG 1: max_steps controlled by env var — never hardcoded.
        # Run locally:  SMOKE_TEST=1 python train/train_lora.py
        # Run on SOL:   (no env var set) → trains all epochs
        max_steps                   = 2 if smoke else -1,
    )

    trainer = Trainer(
        model         = model,
        args          = training_args,
        train_dataset = train_dataset,
        eval_dataset  = val_dataset,
        data_collator = collator,
    )

    # Resume from checkpoint if available
    checkpoints = sorted(CHECKPOINT.glob("checkpoint-*"))
    if checkpoints:
        latest = str(checkpoints[-1])
        print(f"Resuming from checkpoint: {latest}")
        trainer.train(resume_from_checkpoint=latest)
    else:
        print("Starting training from scratch...")
        trainer.train()

    # Save final LoRA adapter
    final_path = CHECKPOINT / "final"
    model.save_pretrained(final_path)
    processor.save_pretrained(final_path)
    print(f"\nTraining complete! Saved to {final_path}")


if __name__ == "__main__":
    main()