# eval_physbench.py
# PURPOSE: Zero-shot evaluation of the fine-tuned model on PhysBench val split.
# Run AFTER full training: python eval_physbench.py --checkpoint checkpoints/paligemma_lora/final

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from collections import Counter

from src.model import load_inference_model, load_base_model, predict
from src.output_parser import parse_explanation, compute_accuracy

DATA_DIR   = Path("data/physbench_augmented")
RESULTS_DIR = Path("data/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_physbench_eval(model, processor, physbench_path: str, tag: str = "physbench"):
    with open(physbench_path) as f:
        examples = json.load(f)

    print(f"  [PhysBench] Evaluating {len(examples)} examples...")

    results      = []
    explanations = []
    ground_truths = []
    skipped      = 0
    pred_dist    = Counter()

    for ex in tqdm(examples, desc="PhysBench eval"):
        # Skip examples with no image file
        if not ex.get("image_file"):
            skipped += 1
            continue

        image_path = Path(ex["image_file"])

        # Skip video files (PhysBench has some .mp4 examples)
        if image_path.suffix.lower() == ".mp4":
            skipped += 1
            continue

        if not image_path.exists():
            skipped += 1
            continue

        try:
            image      = Image.open(image_path).convert("RGB")
            raw_output = predict(model, processor, image, ex["augmented_prompt"])
            explanation = parse_explanation(raw_output, ex.get("choices"))

            ground_truth = ex.get("answer")   # None — PhysBench withholds labels
            explanations.append(explanation)
            ground_truths.append(ground_truth)
            pred_dist[explanation.choice] += 1

            results.append({
                "id":           ex["id"],
                "image_file":   ex["image_file"],
                "question":     ex.get("question_stem", ""),
                "ground_truth": ground_truth,
                **explanation.to_dict(),
            })

        except Exception as e:
            print(f"  [PhysBench] Error on id {ex['id']}: {e}")
            skipped += 1

    # ── Metrics ───────────────────────────────────────────────────────────
    total        = len(explanations)
    full_parse   = sum(1 for e in explanations if e.parse_ok)
    has_reasoning = sum(1 for e in explanations if e.reasoning)
    avg_conf     = sum(e.confidence for e in explanations) / total if total > 0 else 0
    unparseable  = sum(1 for e in explanations if e.choice == "X")

    print(f"\n  {'='*55}")
    print(f"  PhysBench Eval — {tag}")
    print(f"  {'='*55}")
    print(f"  Total examples    : {len(examples)}")
    print(f"  Evaluated         : {total}")
    print(f"  Skipped           : {skipped}  (no image / video / missing file)")
    print(f"  Full parse rate   : {full_parse/total:.2%}  ({full_parse}/{total})")
    print(f"  Has reasoning     : {has_reasoning}/{total}")
    print(f"  Avg confidence    : {avg_conf:.3f}")
    print(f"  Unparseable (X)   : {unparseable}")
    print(f"  Prediction dist   : {dict(pred_dist)}")
    print(f"\n  Note: PhysBench ground truth labels are withheld.")
    print(f"  Submit predictions to https://physbench.github.io for official accuracy.")
    print(f"  {'='*55}\n")

    summary = {
        "total":            len(examples),
        "evaluated":        total,
        "skipped":          skipped,
        "full_parse_rate":  full_parse / total if total > 0 else 0,
        "has_reasoning":    has_reasoning,
        "avg_confidence":   round(avg_conf, 4),
        "unparseable":      unparseable,
        "prediction_dist":  dict(pred_dist),
    }

    out_path = RESULTS_DIR / f"{tag}_predictions.json"
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "predictions": results}, f, indent=2)
    print(f"  Saved → {out_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PhysBench zero-shot evaluation.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to LoRA checkpoint. If None, evaluates base model.")
    parser.add_argument("--physbench",  type=str,
                        default="data/physbench_augmented/physbench_val.json",
                        help="Path to physbench_val.json")
    parser.add_argument("--tag",        type=str, default="physbench",
                        help="Output file tag")
    args = parser.parse_args()

    # FIX: use load_inference_model (not load_base_model + load_adapter —
    # that API does not exist on AutoModelForImageTextToText)
    if args.checkpoint:
        print(f"Loading fine-tuned model from {args.checkpoint}...")
        model, processor = load_inference_model(args.checkpoint)
    else:
        print("No checkpoint specified — evaluating base model (zero-shot)...")
        model, processor = load_base_model()

    model.eval()
    run_physbench_eval(model, processor, args.physbench, tag=args.tag)