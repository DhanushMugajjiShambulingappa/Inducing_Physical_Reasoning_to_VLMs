# src/evaluator.py
# PURPOSE: Run inference on a split JSON and compute accuracy + explanation
# quality metrics. Updated for free-form PREDICTION/CONFIDENCE/REASONING output.

import json
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from src.model import predict
from src.output_parser import parse_explanation, compute_accuracy, PhysicsExplanation

# ── Constants ─────────────────────────────────────────────────────────────────

RESULTS_DIR = Path("data/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Core Eval Loop ────────────────────────────────────────────────────────────

def evaluate(model, processor, split_path: str,
             output_tag: str = "eval",
             max_examples: int = None) -> dict:
    """
    Run inference on a split JSON file and compute accuracy + parse metrics.

    Args:
        model, processor : Loaded PaliGemma model and processor
        split_path       : Path to split JSON (train/val/test/physbench_val)
        output_tag       : Tag for output filename (e.g. "val", "physbench")
        max_examples     : Cap number of examples (useful for quick checks)

    Returns:
        Summary dict with accuracy and quality metrics.
    """
    with open(split_path) as f:
        examples = json.load(f)

    if max_examples:
        examples = examples[:max_examples]

    print(f"  [Eval] Running on {len(examples)} examples from {split_path}...")

    explanations  = []
    ground_truths = []
    results       = []
    skipped       = 0

    for ex in tqdm(examples, desc="Evaluating"):
        # FIX BUG 2: use image_file as absolute path directly —
        # do NOT join with a hardcoded IMAGES_DIR prefix.
        image_path = Path(ex["image_file"]) if ex.get("image_file") else None

        if image_path is None or not image_path.exists():
            skipped += 1
            continue

        try:
            image = Image.open(image_path).convert("RGB")

            # augmented_prompt is self-contained — built by grounding.py
            # and stored in the JSON at data_prep time. Do not rebuild here.
            raw_output = predict(model, processor, image, ex["augmented_prompt"])

            # Parse structured explanation from raw output
            explanation = parse_explanation(raw_output, ex.get("choices"))

            ground_truth = ex.get("answer")   # None for physbench test split
            explanations.append(explanation)
            ground_truths.append(ground_truth)

            results.append({
                "id":           ex["id"],
                "image_file":   ex["image_file"],
                "question":     ex.get("question_stem", ""),
                "ground_truth": ground_truth,
                **explanation.to_dict(),
                "correct":      (explanation.choice == ground_truth)
                                 if ground_truth else None,
            })

        except Exception as e:
            print(f"  [Eval] Error on id {ex['id']}: {e}")
            skipped += 1

    # ── Compute metrics ───────────────────────────────────────────────────
    metrics = compute_accuracy(explanations, ground_truths)

    # Parse quality breakdown
    total_parsed  = len(explanations)
    full_parse    = sum(1 for e in explanations if e.parse_ok)
    has_reasoning = sum(1 for e in explanations if e.reasoning)
    avg_conf      = (
        sum(e.confidence for e in explanations) / total_parsed
        if total_parsed > 0 else 0.0
    )

    summary = {
        **metrics,
        "skipped":        skipped,
        "full_parse_rate": full_parse / total_parsed if total_parsed > 0 else 0.0,
        "has_reasoning":   has_reasoning,
        "avg_confidence":  round(avg_conf, 4),
    }

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\n  {'='*50}")
    if metrics["accuracy"] is not None:
        print(f"  Accuracy          : {metrics['accuracy']:.4f} "
              f"({metrics['correct']}/{metrics['scored']})")
    else:
        print(f"  Accuracy          : N/A (no ground truth — test split)")
    print(f"  Parse rate        : {summary['full_parse_rate']:.2%} "
          f"({full_parse}/{total_parsed} full PRED+CONF+REASON)")
    print(f"  Has reasoning     : {has_reasoning}/{total_parsed}")
    print(f"  Avg confidence    : {avg_conf:.3f}")
    print(f"  Unparseable (X)   : {metrics['unparseable']}")
    print(f"  Skipped           : {skipped}")
    print(f"  {'='*50}\n")

    # ── Save results ──────────────────────────────────────────────────────
    out_path = RESULTS_DIR / f"{output_tag}_predictions.json"
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "predictions": results}, f, indent=2)
    print(f"  [Eval] Saved → {out_path}")

    return summary


# ── Baseline vs KG Comparison ─────────────────────────────────────────────────

def evaluate_comparison(model, processor, split_path: str,
                        output_tag: str = "comparison",
                        max_examples: int = None) -> dict:
    """
    Run both baseline (no KG) and KG-augmented inference and compare.
    Useful for measuring the KG delta directly.
    Only meaningful when ground truth is available (train/val splits).
    """
    with open(split_path) as f:
        examples = json.load(f)

    if max_examples:
        examples = examples[:max_examples]

    print(f"  [Comparison] Running baseline vs KG on {len(examples)} examples...")

    baseline_exps = []
    kg_exps       = []
    ground_truths = []
    results       = []
    skipped       = 0

    for ex in tqdm(examples, desc="Comparing"):
        image_path = Path(ex["image_file"]) if ex.get("image_file") else None
        if image_path is None or not image_path.exists():
            skipped += 1
            continue

        try:
            image        = Image.open(image_path).convert("RGB")
            choices      = ex.get("choices", {})
            ground_truth = ex.get("answer")

            # ── Baseline: plain prompt, no KG ────────────────────────────
            baseline_prompt = (
                f"[TASK]: physical commonsense reasoning\n\n"
                f"{ex['question_stem']}\n\n"
                f"Answer in this format:\n"
                f"PREDICTION: [your answer]\n"
                f"CONFIDENCE: [0.0-1.0]\n"
                f"REASONING: [2-3 sentences]"
            )
            raw_baseline = predict(model, processor, image, baseline_prompt)
            exp_baseline = parse_explanation(raw_baseline, choices)

            # ── KG-augmented: use precomputed prompt from JSON ────────────
            raw_kg = predict(model, processor, image, ex["augmented_prompt"])
            exp_kg = parse_explanation(raw_kg, choices)

            baseline_exps.append(exp_baseline)
            kg_exps.append(exp_kg)
            ground_truths.append(ground_truth)

            results.append({
                "id":               ex["id"],
                "question":         ex.get("question_stem", ""),
                "ground_truth":     ground_truth,
                "baseline":         exp_baseline.to_dict(),
                "kg_augmented":     exp_kg.to_dict(),
                "baseline_correct": (exp_baseline.choice == ground_truth)
                                     if ground_truth else None,
                "kg_correct":       (exp_kg.choice == ground_truth)
                                     if ground_truth else None,
            })

        except Exception as e:
            print(f"  [Comparison] Error on id {ex['id']}: {e}")
            skipped += 1

    # ── Metrics ───────────────────────────────────────────────────────────
    baseline_metrics = compute_accuracy(baseline_exps, ground_truths)
    kg_metrics       = compute_accuracy(kg_exps,       ground_truths)

    b_acc = baseline_metrics["accuracy"]
    k_acc = kg_metrics["accuracy"]
    delta = (k_acc - b_acc) if (b_acc is not None and k_acc is not None) else None

    print(f"\n  {'='*50}")
    print(f"  Baseline accuracy     : "
          f"{b_acc:.4f} ({baseline_metrics['correct']}/{baseline_metrics['scored']})"
          if b_acc is not None else "  Baseline accuracy     : N/A")
    print(f"  KG-augmented accuracy : "
          f"{k_acc:.4f} ({kg_metrics['correct']}/{kg_metrics['scored']})"
          if k_acc is not None else "  KG-augmented accuracy : N/A")
    if delta is not None:
        print(f"  Delta (KG - Baseline) : {delta:+.4f}")
    print(f"  Skipped               : {skipped}")
    print(f"  {'='*50}\n")

    # ── Save ──────────────────────────────────────────────────────────────
    out = RESULTS_DIR / f"{output_tag}_comparison.json"
    with open(out, "w") as f:
        json.dump({
            "baseline_metrics": baseline_metrics,
            "kg_metrics":       kg_metrics,
            "delta":            delta,
            "skipped":          skipped,
            "predictions":      results,
        }, f, indent=2)
    print(f"  [Comparison] Saved → {out}")

    return {"baseline": b_acc, "kg_augmented": k_acc, "delta": delta}


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate PaliGemma LoRA on a split JSON file."
    )
    parser.add_argument("--checkpoint",   type=str, default=None,
                        help="LoRA checkpoint path. If None, uses base model.")
    parser.add_argument("--split",        type=str, required=True,
                        help="Path to split JSON (e.g. data/physbench_augmented/val.json)")
    parser.add_argument("--tag",          type=str, default="eval",
                        help="Output file tag (default: eval)")
    parser.add_argument("--mode",         type=str, default="eval",
                        choices=["eval", "comparison"],
                        help="eval = KG-augmented only; comparison = baseline vs KG")
    parser.add_argument("--max_examples", type=int, default=None,
                        help="Cap number of examples (for quick checks)")
    args = parser.parse_args()

    from src.model import load_inference_model, load_base_model
    if args.checkpoint:
        model, processor = load_inference_model(args.checkpoint)
    else:
        model, processor = load_base_model()

    model.eval()

    if args.mode == "comparison":
        evaluate_comparison(model, processor, args.split,
                            output_tag=args.tag,
                            max_examples=args.max_examples)
    else:
        evaluate(model, processor, args.split,
                 output_tag=args.tag,
                 max_examples=args.max_examples)