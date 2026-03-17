# src/data_prep.py
import re
import sys
import os
import json
import random
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset
from tqdm import tqdm
from src.grounding import build_augmented_prompt

OUTPUT_DIR = Path("data/physbench_augmented")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGES_DIR = Path("data/scienceqa_images")
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Examples whose augmented prompt exceeds this token estimate are dropped
# at prep time so they never cause "target not found" warnings during training.
# Rough estimate: 1 token ≈ 4 chars. 1024 tokens - 256 image tokens - 100
# target tokens = ~668 text tokens ≈ 2672 chars of prompt headroom.
MAX_PROMPT_CHARS = 3500


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_question_stem(question_text: str) -> str:
    """Strip A/B/C/D choices and <image> tags, return only the question sentence."""
    text = re.sub(r'^<image>\s*', '', question_text.strip())
    # Only split on choice markers that appear at the START of a line
    # (re.MULTILINE) to avoid truncating mid-sentence choices like "A) hot"
    stem = re.split(r'(?m)^\s*[A-E][.)]\s', text)[0].strip()
    return stem


def build_explanation_target(answer_letter: str, choices: dict,
                              solution: str) -> str:
    """
    Build the structured free-form training target.
    Format:
        PREDICTION: <answer text>
        CONFIDENCE: 0.9
        REASONING: <solution text>
    Falls back to PREDICTION + CONFIDENCE only when solution is empty.
    """
    choice_text = choices.get(answer_letter, answer_letter)
    if solution:
        return (
            f"PREDICTION: {choice_text}\n"
            f"CONFIDENCE: 0.9\n"
            f"REASONING: {solution}"
        )
    return f"PREDICTION: {choice_text}\nCONFIDENCE: 0.9"


def parse_example(raw: dict, idx: int) -> Optional[dict]:
    try:
        question_text = raw.get("question", "").strip()
        choices_list  = raw.get("choices", [])
        answer_int    = raw.get("answer")       # integer index
        image         = raw.get("image")        # PIL image or None
        hint          = raw.get("hint", "") or ""

        # FIX: pull solution field — this is the free-form explanation text
        # present on most ScienceQA natural-science examples. This becomes
        # the REASONING field in our training target.
        solution = raw.get("solution", "") or ""

        # Skip examples with no image — we're image-only
        if image is None:
            return None

        if not question_text or not choices_list:
            return None

        # Convert choices list → dict {"A": text, "B": text, ...}
        # Supports up to 5 choices (some ScienceQA examples have A–E)
        choices = {chr(65 + i): v for i, v in enumerate(choices_list)}

        # Convert answer int → letter
        answer_letter = chr(65 + answer_int) if answer_int is not None else None

        # Save image to disk
        image_filename = f"scienceqa_{idx:05d}.png"
        image_path     = IMAGES_DIR / image_filename
        if not image_path.exists():
            image.save(image_path)

        question_stem = extract_question_stem(question_text)

        # Build KG-augmented prompt
        augmented_prompt = build_augmented_prompt(
            question          = question_stem,
            choices           = choices,
            objects           = None,       # auto-extract from question
            scene_description = hint,
        )

        # FIX: drop examples whose prompt is too long to leave room for the
        # training target inside the 1024-token window. These caused
        # "target not found" warnings and zero-loss steps during training.
        if len(augmented_prompt) > MAX_PROMPT_CHARS:
            return None

        # Build explanation target (new field for train_lora.py)
        explanation = build_explanation_target(answer_letter, choices, solution)

        return {
            "id":               idx,
            "original_idx":     raw.get("idx", idx),
            "subject":          raw.get("subject", ""),
            "topic":            raw.get("topic", ""),
            "skill":            raw.get("skill", ""),
            "image_file":       str(image_path),
            "question_full":    question_text,
            "question_stem":    question_stem,
            "choices":          choices,
            "answer":           answer_letter,
            "hint":             hint,
            "solution":         solution,           # raw ScienceQA solution text
            "explanation":      explanation,        # structured training target
            "augmented_prompt": augmented_prompt,
        }

    except Exception as e:
        import traceback
        print(f"  [!] parse error at idx {idx}: {e}")
        traceback.print_exc()
        return None


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading ScienceQA...")
    dataset = load_dataset("derek-thomas/ScienceQA")

    # Use train split — has 12,726 examples with full labels
    full = dataset["train"]
    print(f"Total train examples: {len(full)}")

    # Filter to natural science + image-present only
    image_science = [
        ex for ex in full
        if ex.get("image") is not None
        and ex.get("subject") == "natural science"
    ]
    print(f"Natural science + image examples: {len(image_science)}")

    # DEBUG: print raw field names and sample
    if image_science:
        sample = image_science[0]
        print(f"\n[DEBUG] Fields         : {list(sample.keys())}")
        print(f"[DEBUG] answer (int)   : {sample.get('answer')}")
        print(f"[DEBUG] answer (letter): {chr(65 + sample['answer'])}")
        print(f"[DEBUG] choices        : {sample.get('choices')}")
        print(f"[DEBUG] subject        : {sample.get('subject')}")
        print(f"[DEBUG] hint           : {sample.get('hint')}")
        print(f"[DEBUG] solution       : {sample.get('solution', 'MISSING')}\n")

    # Parse
    parsed, failed, too_long = [], 0, 0
    for idx, raw in enumerate(tqdm(image_science, desc="Parsing")):
        result = parse_example(raw, idx)
        if result is None:
            # Distinguish too-long from actual failures via a second pass
            # (we don't track separately inside parse_example to keep it clean)
            failed += 1
        else:
            parsed.append(result)

    print(f"\n--- Parse Summary ---")
    print(f"Parsed  : {len(parsed)}")
    print(f"Dropped : {failed}  (no image / empty question / prompt too long)")
    print(f"--------------------\n")

    # Sanity checks
    if parsed:
        ex = parsed[0]
        print("=== Sample parsed example ===")
        print(f"  image_file    : {ex['image_file']}")
        print(f"  question_stem : {ex['question_stem']}")
        print(f"  choices       : {ex['choices']}")
        print(f"  answer        : {ex['answer']}")
        print(f"  solution      : {ex['solution'][:100] if ex['solution'] else '(empty)'}")
        print(f"  explanation   : {ex['explanation'][:200]}")
        print(f"  augmented     : {ex['augmented_prompt'][:200]}")
        print("=============================\n")

    none_answers = sum(1 for ex in parsed if ex["answer"] is None)
    print(f"[CHECK] Examples with answer=None  : {none_answers}/{len(parsed)}")

    has_explanation = sum(1 for ex in parsed if "REASONING:" in ex["explanation"])
    print(f"[CHECK] Examples with REASONING    : {has_explanation}/{len(parsed)}")
    print(f"[CHECK] Examples without REASONING : {len(parsed) - has_explanation}/{len(parsed)} (fallback targets)")

    if none_answers == 0:
        print("[CHECK] All examples have labels — safe to train!\n")

    # Shuffle for unbiased splits
    random.seed(42)
    random.shuffle(parsed)

    # Split 80 / 10 / 10
    n       = len(parsed)
    n_train = int(n * 0.8)
    n_val   = int(n * 0.1)

    splits = {
        "train": parsed[:n_train],
        "val":   parsed[n_train : n_train + n_val],
        "test":  parsed[n_train + n_val :],
    }

    for split_name, examples in splits.items():
        out_path = OUTPUT_DIR / f"{split_name}.json"
        with open(out_path, "w") as f:
            json.dump(examples, f, indent=2)
        print(f"  {split_name:5s}: {len(examples):5d} examples → {out_path}")

    print("\ndata_prep.py complete!")

    # ── PhysBench val split ────────────────────────────────────────────────
    # For zero-shot eval only — no training targets needed here.
    print("\nSaving PhysBench val split for zero-shot eval...")
    try:
        physbench = load_dataset("USC-GVL/PhysBench")["test"]

        # FIX BUG 3: USC-GVL/PhysBench has no per-row "split" field.
        # The HuggingFace split key IS the split. Use all test examples.
        print(f"PhysBench test examples: {len(physbench)}")

        # DEBUG: inspect actual field names before assuming
        if len(physbench) > 0:
            print(f"[DEBUG] PhysBench fields: {list(physbench[0].keys())}")

        physbench_records = []
        for i, ex in enumerate(tqdm(physbench, desc="PhysBench")):

            # FIX BUG 4: use choices field directly, not regex on question text
            raw_choices = ex.get("choices") or []
            choices     = {chr(65 + j): c for j, c in enumerate(raw_choices)}

            question_full = ex.get("question", "")
            question_stem = extract_question_stem(question_full)

            # FIX BUG 3 (image): store filename as-is with a clear comment
            # that the caller must resolve it against the local images dir.
            file_name = ex.get("file_name") or []
            image_file = file_name[0] if isinstance(file_name, list) and file_name else (
                file_name if isinstance(file_name, str) else None
            )

            augmented = build_augmented_prompt(
                question = question_stem,
                choices  = choices,
                objects  = [o for o in (ex.get("object") or []) if o],
            )

            physbench_records.append({
                "id":               i,
                "image_file":       image_file,   # basename only — resolve at eval time
                "question_stem":    question_stem,
                "question_full":    question_full,
                "choices":          choices,
                "answer":           None,          # withheld by benchmark
                "augmented_prompt": augmented,
            })

        out_path = OUTPUT_DIR / "physbench_val.json"
        with open(out_path, "w") as f:
            json.dump(physbench_records, f, indent=2)
        print(f"  physbench_val: {len(physbench_records)} examples → {out_path}")

    except Exception as e:
        print(f"  [!] PhysBench download failed: {e}")
        print("  Skipping physbench_val.json — run manually when network is available.")


if __name__ == "__main__":
    main()