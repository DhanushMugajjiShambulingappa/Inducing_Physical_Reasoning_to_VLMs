# src/model.py
import re
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model, TaskType, PeftModel


# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_ID    = "google/paligemma-3b-pt-448"
DEVICE      = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
TORCH_DTYPE = torch.bfloat16 if DEVICE in ("cuda", "mps") else torch.float32


# ── LoRA Config ───────────────────────────────────────────────────────────────

LORA_CONFIG = LoraConfig(
    task_type      = TaskType.CAUSAL_LM,
    r              = 16,
    lora_alpha     = 32,
    lora_dropout   = 0.05,
    bias           = "none",
    # FIX BUG 2: verified Gemma-2 LM backbone module names.
    # gate_proj / up_proj / down_proj exist in Gemma's MLP — confirmed safe.
    # If you hit a PEFT KeyError, run the name-check snippet in __main__ below.
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)


# ── Model Loader ──────────────────────────────────────────────────────────────

def load_base_model(freeze_vision: bool = True):
    """
    Load PaliGemma-3B with LoRA adapters for fine-tuning.
    freeze_vision=True keeps the image encoder frozen (standard for LoRA fine-tuning).
    """
    print(f"  [Model] Loading PaliGemma-3B on {DEVICE} ({TORCH_DTYPE})...")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype = TORCH_DTYPE,   # FIX CRIT 1: was dtype= (wrong kwarg, caused float32 load + OOM)
        device_map  = "auto",
    )

    # Freeze vision encoder — only fine-tune the language model
    if freeze_vision:
        for name, param in model.named_parameters():
            if "vision_tower" in name or "multi_modal_projector" in name:
                param.requires_grad = False

    # Wrap with LoRA
    model = get_peft_model(model, LORA_CONFIG)

    # FIX WARN 2: required for gradient checkpointing + PEFT to work together.
    # Without this, gradients are silently dropped on the first layer and
    # LoRA adapters do not update.
    model.enable_input_require_grads()

    model.print_trainable_parameters()

    return model, processor


def load_inference_model(checkpoint_path: str):
    """
    Load a fine-tuned LoRA checkpoint for inference.
    """
    print(f"  [Model] Loading checkpoint: {checkpoint_path}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype = TORCH_DTYPE,   # FIX CRIT 1: was dtype=
        device_map  = "auto",
    )

    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()

    return model, processor


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(
    model,
    processor,
    image: Image.Image,
    prompt: str,
    max_new_tokens: int = 200,   # increased from 16 — free-form explanations need room
) -> str:
    """
    Run a single inference pass.
    For the new explanation format, returns the full structured output string:
      PREDICTION: ...
      CONFIDENCE: ...
      REASONING: ...
    """
    inputs = processor(
        images         = image,
        text           = prompt,
        return_tensors = "pt",
    ).to(model.device, dtype=TORCH_DTYPE)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens = max_new_tokens,
            do_sample      = False,
        )

    # Decode only newly generated tokens
    input_len = inputs["input_ids"].shape[-1]
    generated = output_ids[0][input_len:]
    decoded   = processor.decode(generated, skip_special_tokens=True).strip()

    return decoded


def extract_choice(raw_output: str) -> str:
    """
    Parse model output to a single A/B/C/D letter.
    Kept for backward compatibility with baseline (no-KG) MCQ runs.
    For the new explanation format, use src.output_parser.parse_explanation() instead.
    """
    match = re.search(r'\b([A-D])\b', raw_output.upper())
    return match.group(1) if match else "X"   # X = unparseable


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Uncomment to verify all LoRA target module names exist before training:
    # base = AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype=TORCH_DTYPE)
    # all_names = [n for n, _ in base.named_modules()]
    # for t in LORA_CONFIG.target_modules:
    #     found = any(t in n for n in all_names)
    #     print(f"  {'OK' if found else 'MISSING'} : {t}")

    model, processor = load_base_model()
    print(f"\n  [Model] Device : {DEVICE}")
    print(f"  [Model] dtype  : {TORCH_DTYPE}")
    print("  [Model] model.py sanity check passed")