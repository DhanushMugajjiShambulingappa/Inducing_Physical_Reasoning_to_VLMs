# src/inference.py
# PURPOSE: Single-image and full-dataset inference for the KG-augmented VLM.
# Updated for free-form PREDICTION/CONFIDENCE/REASONING output format.

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import argparse
from pathlib import Path
from PIL import Image

from src.model import load_inference_model, load_base_model, predict, DEVICE
from src.grounding import build_augmented_prompt
from src.output_parser import parse_explanation, PhysicsExplanation


# ── Single Image Inference ────────────────────────────────────────────────────

def run_single(model, processor,
               image_path: str,
               question: str,
               choices: dict = None) -> dict:
    """
    Run baseline vs KG-augmented inference on a single image.

    Args:
        model, processor : Loaded model and processor
        image_path       : Path to the image file
        question         : Free-form question string
        choices          : Optional dict {"A": text, ...} for letter extraction.
                           Not required for free-form output — pass None if
                           you don't have MCQ choices.

    Returns:
        Dict with baseline and kg_augmented PhysicsExplanation results.
    """
    image = Image.open(image_path).convert("RGB")

    # ── Baseline (no KG) ──────────────────────────────────────────────────
    baseline_prompt = (
        f"[TASK]: physical commonsense reasoning\n\n"
        f"{question}\n\n"
        f"Answer in this format:\n"
        f"PREDICTION: [your answer]\n"
        f"CONFIDENCE: [0.0-1.0]\n"
        f"REASONING: [2-3 sentences]"
    )
    raw_baseline    = predict(model, processor, image, baseline_prompt)
    exp_baseline    = parse_explanation(raw_baseline, choices)

    # ── KG-Augmented ──────────────────────────────────────────────────────
    # build_augmented_prompt is called live here (single-image mode only).
    # For full-dataset inference, always use precomputed augmented_prompt
    # from the JSON — calling this live on thousands of examples is too slow.
    augmented_prompt = build_augmented_prompt(
        question = question,
        choices  = choices or {},
    )
    raw_kg  = predict(model, processor, image, augmented_prompt)
    exp_kg  = parse_explanation(raw_kg, choices)

    # ── Extract KG facts section for display ──────────────────────────────
    try:
        kg_facts = (augmented_prompt
                    .split("[RETRIEVED PHYSICAL KNOWLEDGE]:")[1]
                    .split("[RELEVANT PHYSICS RULES]")[0]
                    .strip())
    except Exception:
        kg_facts = "N/A"

    # ── Print Results ─────────────────────────────────────────────────────
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  Question    : {question}")
    if choices:
        print(f"  Choices     : {choices}")
    print(f"{'-'*60}")
    print(f"  [BASELINE]")
    print(f"  Prediction  : {exp_baseline.prediction}")
    print(f"  Confidence  : {exp_baseline.confidence:.2f}")
    print(f"  Reasoning   : {exp_baseline.reasoning[:120]}{'...' if len(exp_baseline.reasoning) > 120 else ''}")
    print(f"  Choice      : {exp_baseline.choice}")
    print(f"{'-'*60}")
    print(f"  [KG-AUGMENTED]")
    print(f"  Prediction  : {exp_kg.prediction}")
    print(f"  Confidence  : {exp_kg.confidence:.2f}")
    print(f"  Reasoning   : {exp_kg.reasoning[:120]}{'...' if len(exp_kg.reasoning) > 120 else ''}")
    print(f"  Choice      : {exp_kg.choice}")
    print(f"{'-'*60}")
    print(f"  KG facts used:\n{kg_facts[:400]}{'...' if len(kg_facts) > 400 else ''}")
    print(f"{sep}\n")

    return {
        "question":     question,
        "choices":      choices,
        "baseline":     exp_baseline.to_dict(),
        "kg_augmented": exp_kg.to_dict(),
        "kg_facts":     kg_facts,
    }


# ── Full Dataset Inference ────────────────────────────────────────────────────

def run_dataset(model, processor,
                split_path: str,
                output_tag: str = "inference",
                max_examples: int = None) -> dict:
    """
    Run KG-augmented inference on an entire split JSON.
    Uses precomputed augmented_prompt from the JSON — no live KG calls.

    For accuracy comparison (baseline vs KG), use evaluator.py's
    evaluate_comparison() instead — this function is inference-only.
    """
    from tqdm import tqdm

    with open(split_path) as f:
        examples = json.load(f)

    if max_examples:
        examples = examples[:max_examples]

    print(f"  [Inference] Running on {len(examples)} examples...")

    results  = []
    skipped  = 0
    correct  = 0
    scored   = 0

    for ex in tqdm(examples, desc="Inference"):
        # FIX BUG 5: use image_file as absolute path directly —
        # do NOT join with images_dir prefix (image_file is already absolute)
        image_path = Path(ex["image_file"]) if ex.get("image_file") else None
        if image_path is None or not image_path.exists():
            skipped += 1
            continue

        try:
            image        = Image.open(image_path).convert("RGB")
            ground_truth = ex.get("answer")

            # Use precomputed prompt — never rebuild KG at inference time
            raw_output  = predict(model, processor, image, ex["augmented_prompt"])
            explanation = parse_explanation(raw_output, ex.get("choices"))

            is_correct = None
            if ground_truth:
                is_correct = (explanation.choice == ground_truth)
                scored += 1
                if is_correct:
                    correct += 1

            results.append({
                "id":           ex["id"],
                "image_file":   ex["image_file"],
                "question":     ex.get("question_stem", ""),
                "ground_truth": ground_truth,
                **explanation.to_dict(),
                "correct":      is_correct,
            })

        except Exception as e:
            print(f"  [Inference] Error on id {ex['id']}: {e}")
            skipped += 1

    # ── Summary ───────────────────────────────────────────────────────────
    accuracy = correct / scored if scored > 0 else None
    summary  = {
        "total":    len(examples),
        "scored":   scored,
        "correct":  correct,
        "accuracy": accuracy,
        "skipped":  skipped,
    }

    print(f"\n  {'='*50}")
    if accuracy is not None:
        print(f"  Accuracy : {accuracy:.4f} ({correct}/{scored})")
    else:
        print(f"  Accuracy : N/A (no ground truth)")
    print(f"  Skipped  : {skipped}")
    print(f"  {'='*50}\n")

    # ── Save ──────────────────────────────────────────────────────────────
    out = Path("data/results") / f"{output_tag}_predictions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"summary": summary, "predictions": results}, f, indent=2)
    print(f"  [Inference] Saved → {out}")

    return summary


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run KG-augmented inference with PaliGemma."
    )
    parser.add_argument("--checkpoint",   type=str, default=None,
                        help="LoRA checkpoint path. If None, uses base model.")
    parser.add_argument("--image",        type=str, default=None,
                        help="Path to a single image for single-image mode.")
    parser.add_argument("--question",     type=str, default=None,
                        help="Question string for single-image mode.")
    parser.add_argument("--choices",      type=str, nargs="+", default=None,
                        help="Optional MCQ choices: 'A. text' 'B. text' ...")
    parser.add_argument("--split",        type=str, default=None,
                        help="Path to split JSON for full-dataset mode.")
    parser.add_argument("--tag",          type=str, default="inference",
                        help="Output file tag.")
    parser.add_argument("--max_examples", type=int, default=None,
                        help="Cap number of examples.")
    args = parser.parse_args()

    # Load model
    if args.checkpoint:
        model, processor = load_inference_model(args.checkpoint)
    else:
        model, processor = load_base_model()
    model.eval()

    # ── Single image mode ─────────────────────────────────────────────────
    if args.image and args.question:
        choices = None
        if args.choices:
            choices = {}
            for c in args.choices:
                if ". " in c:
                    letter, text = c.split(". ", 1)
                    choices[letter.strip()] = text.strip()
        run_single(model, processor, args.image, args.question, choices)

    # ── Full dataset mode ─────────────────────────────────────────────────
    elif args.split:
        run_dataset(model, processor, args.split,
                    output_tag=args.tag,
                    max_examples=args.max_examples)

    else:
        parser.print_help()