# src/output_parser.py
# PURPOSE: Parse structured free-form explanations from raw PaliGemma output.
# Used by both evaluator.py and inference.py — single source of truth for
# output parsing logic.

import re
from dataclasses import dataclass, field
from typing import Optional


# ── Output Schema ─────────────────────────────────────────────────────────────

@dataclass
class PhysicsExplanation:
    """
    Structured output from the model for a single example.

    Fields:
        prediction  : The model's answer text (e.g. "Rubber ball")
        confidence  : Float 0.0–1.0 parsed from CONFIDENCE field
        reasoning   : Free-form reasoning text from REASONING field
        raw_output  : The original unmodified model output string
        parse_ok    : True if all three fields were found and parsed cleanly
        choice      : Single letter A/B/C/D/E extracted from prediction text,
                      or "X" if unparseable. Used for accuracy scoring against
                      ground truth answer letters.
    """
    prediction  : str            = ""
    confidence  : float          = 0.0
    reasoning   : str            = ""
    raw_output  : str            = ""
    parse_ok    : bool           = False
    choice      : str            = "X"

    def to_dict(self) -> dict:
        return {
            "prediction":  self.prediction,
            "confidence":  self.confidence,
            "reasoning":   self.reasoning,
            "raw_output":  self.raw_output,
            "parse_ok":    self.parse_ok,
            "choice":      self.choice,
        }


# ── Core Parser ───────────────────────────────────────────────────────────────

def parse_explanation(raw_output: str,
                      choices: Optional[dict] = None) -> PhysicsExplanation:
    """
    Parse a raw model output string into a PhysicsExplanation.

    Expected format:
        PREDICTION: <answer text>
        CONFIDENCE: <float>
        REASONING: <explanation text>

    Robust to:
        - Missing fields (partial output, truncation)
        - Extra whitespace or newlines
        - CONFIDENCE values outside [0,1] (clamped)
        - Model outputting just a letter ("A") with no structure
        - Model outputting a full sentence without the field headers

    Args:
        raw_output: Raw string from model.generate() → processor.decode()
        choices:    Optional dict {"A": text, ...} from the example.
                    Used to match prediction text back to a choice letter
                    when the model outputs the full answer text rather than
                    a letter.

    Returns:
        PhysicsExplanation with all fields populated as best as possible.
    """
    result = PhysicsExplanation(raw_output=raw_output)

    if not raw_output or not raw_output.strip():
        return result

    text = raw_output.strip()

    # ── Extract PREDICTION ────────────────────────────────────────────────
    pred_match = re.search(
        r'PREDICTION\s*:\s*(.+?)(?=\nCONFIDENCE|\nREASONING|$)',
        text, re.IGNORECASE | re.DOTALL
    )
    if pred_match:
        result.prediction = pred_match.group(1).strip()

    # ── Extract CONFIDENCE ────────────────────────────────────────────────
    conf_match = re.search(
        r'CONFIDENCE\s*:\s*([0-9]*\.?[0-9]+)',
        text, re.IGNORECASE
    )
    if conf_match:
        try:
            conf = float(conf_match.group(1))
            result.confidence = max(0.0, min(1.0, conf))  # clamp to [0,1]
        except ValueError:
            result.confidence = 0.0

    # ── Extract REASONING ─────────────────────────────────────────────────
    reason_match = re.search(
        r'REASONING\s*:\s*(.+)',
        text, re.IGNORECASE | re.DOTALL
    )
    if reason_match:
        result.reasoning = reason_match.group(1).strip()

    # ── Determine parse_ok ────────────────────────────────────────────────
    result.parse_ok = bool(result.prediction and result.reasoning)

    # ── Extract choice letter ─────────────────────────────────────────────
    # Priority order:
    # 1. Direct letter in PREDICTION field ("A", "A.", "(A)", "A)")
    # 2. Match prediction text against choices dict (fuzzy)
    # 3. Scan entire raw output for a standalone A/B/C/D/E letter
    # 4. Fall back to "X"

    result.choice = _extract_choice_from_prediction(
        result.prediction, choices, raw_output
    )

    return result


def _extract_choice_from_prediction(prediction: str,
                                     choices: Optional[dict],
                                     raw_output: str) -> str:
    """Extract a single A–E letter from the prediction and fallback sources."""

    # 1. Direct letter pattern in prediction text
    if prediction:
        direct = re.search(r'^\s*\(?([A-E])[.):]?\s*$', prediction.strip(), re.IGNORECASE)
        if direct:
            return direct.group(1).upper()

        # Also check if prediction starts with a letter label: "A. Rubber ball"
        labeled = re.search(r'^\s*([A-E])[.):\s]', prediction.strip(), re.IGNORECASE)
        if labeled:
            return labeled.group(1).upper()

    # 2. Match prediction text against choices dict (case-insensitive substring)
    if choices and prediction:
        pred_lower = prediction.lower().strip()
        for letter, choice_text in choices.items():
            if pred_lower == choice_text.lower().strip():
                return letter.upper()
        # Looser match: prediction is contained in choice text or vice versa
        for letter, choice_text in choices.items():
            ct = choice_text.lower().strip()
            if pred_lower in ct or ct in pred_lower:
                return letter.upper()

    # 3. Scan raw output for standalone letter
    letter_match = re.search(r'\b([A-E])\b', raw_output.upper())
    if letter_match:
        return letter_match.group(1)

    return "X"


# ── Batch Helper ──────────────────────────────────────────────────────────────

def parse_batch(raw_outputs: list,
                choices_list: Optional[list] = None) -> list:
    """
    Parse a list of raw outputs. choices_list should be a parallel list of
    choice dicts (one per example), or None to skip choice matching.

    Returns a list of PhysicsExplanation objects.
    """
    if choices_list is None:
        choices_list = [None] * len(raw_outputs)

    return [
        parse_explanation(raw, choices)
        for raw, choices in zip(raw_outputs, choices_list)
    ]


# ── Accuracy Helpers ──────────────────────────────────────────────────────────

def compute_accuracy(explanations: list, ground_truths: list) -> dict:
    """
    Compute accuracy metrics over a list of PhysicsExplanation objects.

    Args:
        explanations:  List of PhysicsExplanation objects
        ground_truths: Parallel list of ground truth answer letters ("A"–"E")
                       Use None for examples without ground truth (test split)

    Returns dict with:
        accuracy        : Float accuracy on examples with ground truth
        total           : Total examples
        correct         : Count of correct predictions
        no_ground_truth : Count of examples without ground truth
        parse_failures  : Count of examples where parse_ok=False
        unparseable     : Count of examples where choice="X"
    """
    correct         = 0
    total_scored    = 0
    no_gt           = 0
    parse_failures  = 0
    unparseable     = 0

    for exp, gt in zip(explanations, ground_truths):
        if not exp.parse_ok:
            parse_failures += 1
        if exp.choice == "X":
            unparseable += 1

        if gt is None:
            no_gt += 1
            continue

        total_scored += 1
        if exp.choice == gt.upper():
            correct += 1

    return {
        "accuracy":        correct / total_scored if total_scored > 0 else None,
        "total":           len(explanations),
        "correct":         correct,
        "scored":          total_scored,
        "no_ground_truth": no_gt,
        "parse_failures":  parse_failures,
        "unparseable":     unparseable,
    }


# ── Quick Test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_cases = [
        # Normal well-formed output
        (
            "PREDICTION: Rubber ball\nCONFIDENCE: 0.9\n"
            "REASONING: Rubber is elastic and stores energy on impact, "
            "allowing it to rebound. Glass is brittle and shatters.",
            {"A": "Rubber ball", "B": "Glass ball", "C": "Both", "D": "Neither"}
        ),
        # Model outputs just a letter
        (
            "A",
            {"A": "Rubber ball", "B": "Glass ball"}
        ),
        # Model outputs letter with label
        (
            "PREDICTION: A. Rubber ball\nCONFIDENCE: 0.85\nREASONING: Rubber bounces.",
            {"A": "Rubber ball", "B": "Glass ball"}
        ),
        # Partial output — only PREDICTION
        (
            "PREDICTION: Glass shatters on impact",
            {"A": "Rubber ball", "B": "Glass shatters on impact"}
        ),
        # Completely unparseable
        (
            "I don't know the answer to this question.",
            None
        ),
        # Confidence out of range
        (
            "PREDICTION: Both equally\nCONFIDENCE: 1.5\nREASONING: Same height same speed.",
            {"A": "Rubber", "B": "Glass", "C": "Both equally"}
        ),
    ]

    print("=" * 60)
    print("output_parser.py test cases")
    print("=" * 60)

    for i, (raw, choices) in enumerate(test_cases):
        result = parse_explanation(raw, choices)
        print(f"\nCase {i+1}:")
        print(f"  raw        : {raw[:60]}{'...' if len(raw) > 60 else ''}")
        print(f"  prediction : {result.prediction}")
        print(f"  confidence : {result.confidence}")
        print(f"  reasoning  : {result.reasoning[:60]}{'...' if len(result.reasoning) > 60 else ''}")
        print(f"  choice     : {result.choice}")
        print(f"  parse_ok   : {result.parse_ok}")

    # Accuracy test
    exps = [parse_explanation(raw, c) for raw, c in test_cases]
    gts  = ["A", "A", "A", "B", None, "C"]
    metrics = compute_accuracy(exps, gts)
    print(f"\nAccuracy metrics: {metrics}")