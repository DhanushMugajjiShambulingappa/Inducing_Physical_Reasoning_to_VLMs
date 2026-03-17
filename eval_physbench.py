# eval_physbench.py
import json
import torch
from pathlib import Path
from PIL import Image
from collections import Counter
from transformers import AutoProcessor
from src.model import load_base_model, MODEL_ID

DATA_DIR   = Path("data/physbench_augmented")
CHECKPOINT = Path("checkpoints/paligemma_lora/final")
device     = "mps" if torch.backends.mps.is_available() else "cpu"

def predict(ex):
    """Predict answer letter from augmented prompt."""
    # Skip videos
    if not ex.get("image_file"):
        return "NO_IMAGE"
    if Path(ex["image_file"]).suffix.lower() == ".mp4":
        return "SKIP_VIDEO"
    
    # Skip missing images
    if not Path(ex["image_file"]).exists():
        return "MISSING_FILE"
    
    try:
        image  = Image.open(ex["image_file"]).convert("RGB")
        prompt = ex["augmented_prompt"]
        
        inputs = processor(
            images   = image,
            text     = f"<image>{prompt}\n",
            return_tensors="pt",
        ).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=4,
                do_sample=False,
                temperature=0.0,
            )
        
        generated = processor.batch_decode(
            outputs[:, inputs["input_ids"].shape[1]:], 
            skip_special_tokens=True
        )[0].strip()
        
        return generated if generated in "ABCD" else "X"
    
    except Exception as e:
        return f"ERROR_{str(e)[:10]}"

# Load model + LoRA
print("Loading model + LoRA...")
model, processor = load_base_model(freeze_vision=True)
model.load_adapter(str(CHECKPOINT), "kg_lora")
model.set_adapter("kg_lora")
model.eval()

# Load PhysBench val
print("Loading PhysBench val...")
with open(DATA_DIR / "physbench_val.json") as f:
    physbench_val = json.load(f)

# Filter valid examples
valid_examples = []
for ex in physbench_val:
    status = predict(ex)
    if status in "ABCDX":
        valid_examples.append((ex, status))

print(f"Valid predictions: {len(valid_examples)} / {len(physbench_val)}")

# Show first 20
print("\nFirst 20 predictions:")
results = Counter()
for i, (ex, pred) in enumerate(valid_examples[:20]):
    results[pred] += 1
    q = ex['question_stem'][:60] + "..." if len(ex['question_stem']) > 60 else ex['question_stem']
    print(f"{i+1:2d}. {q} → {pred}")

print(f"\nDistribution: {dict(results)}")
print("✅ Baseline eval complete!")
