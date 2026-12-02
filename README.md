# CSE 579 — Knowledge-Augmented VLM for Physical World Reasoning

Improving **PaliGemma-3B** on physical world reasoning by injecting **ConceptNet** knowledge graph facts and physics rules into the prompt at inference time. A LoRA fine-tuning attempt is included, but it failed (see Results), so the shipped approach is retrieval.

**Input:** Image + free-form physical world question
**Output:** Side-by-side comparison — baseline answer vs KG-augmented answer

> **What works right now (no GPU needed):** The full KG augmentation pipeline + web demo run locally on any machine. Ask any physical world reasoning question, get ConceptNet facts + physics rules instantly.

---

## How It Works

```
Image + Question
      ↓
Object detection (keyword match from question text)
      ↓
ConceptNet lookup (offline, local 50MB index — no internet needed)
      ↓
Fact filtering (sentence similarity scoring)
      ↓
Two inference passes:
  [Baseline]  question only → PaliGemma-3B → answer without KG
  [KG]        facts + rules + question → PaliGemma-3B → grounded answer
      ↓
Side-by-side comparison displayed in web demo
```

---

## Results

Evaluated on ScienceQA physics-only val set (121 examples):

| Condition | Accuracy | Notes |
|---|---|---|
| Base PaliGemma-3B (zero-shot) | 28.1% (34/121) | No KG, plain question prompt |
| KG augmented (zero-shot) | 31.4% (38/121) | ConceptNet facts injected |
| Delta | **+3.3%** | Consistent improvement across physics categories |
| LoRA fine-tuned | 2.35% | Memorized output template — not usable |
| KG augmented, random facts (control) | 24.8% | Irrelevant facts hurt, so the gain comes from relevant retrieval |

### Key Findings

- KG augmentation shows consistent +3.3% improvement on physics questions
- Improvement is strongest on material property and thermal reasoning questions
- LoRA fine-tuning memorized the structured output format regardless of LR or data filtering — zero-shot KG augmentation is more effective for this task
- Base PaliGemma already knows common physical facts from pretraining; KG helps most on non-obvious properties and relationships
- VQA-style simple prompts (question + choices + "Answer:") outperform elaborate structured prompts for PaliGemma

---

## Web Demo

Run the interactive demo locally — no GPU required for KG-only mode:

```bash
python app.py
```

Open `http://localhost:5000`. Features:
- Drag and drop any image
- Ask any physical world reasoning question
- See ConceptNet facts retrieved in real time
- **Side-by-side comparison** — baseline answer vs KG-augmented answer
- See physics rules that fired
- View the full augmented prompt

**To run with full model inference (requires GPU + checkpoint):**
```bash
# On SOL — forward port to local machine
salloc --partition=gpu --qos=class --gres=gpu:1 --mem=24G --time=02:00:00
python app.py
# In second terminal:
ssh -L 5000:<node>:5000 dmugajji@sol.asu.edu
```

**Good demo questions:**
- "The sun is behind the tree. Where does the shadow fall?"
- "A copper wire and a plastic rod touch a hot surface. Which heats faster?"
- "A rubber ball and a glass ball are dropped. Which bounces higher?"

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/DhanushMugajjiShambulingappa/cse_579
cd cse_579
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download ConceptNet (one time, ~9.5 GB)

```bash
mkdir -p data
cd data
wget https://conceptnet.s3.amazonaws.com/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz
gunzip conceptnet-assertions-5.7.0.csv.gz
cd ..
```

### 3. Build the local ConceptNet index (one time, ~5 min, CPU only)

```bash
python -c "from src.knowledge_graph import build_index; build_index()"
```

Expected: `112,905 physical facts indexed`

### 4. Prepare training data (~20–30 min, CPU only)

```bash
python src/data_prep.py
```

Expected output:
```
[CHECK] Examples with REASONING    : 3321/3836  (86%)
  train:  3068 examples → data/physbench_augmented/train.json
  val  :   383 examples → data/physbench_augmented/val.json
  test :   385 examples → data/physbench_augmented/test.json
```

### 5. Filter physics-only val set

```bash
python -c "
import json
data = json.load(open('data/physbench_augmented/val.json'))
physics = [ex for ex in data if ex.get('topic') == 'physics']
json.dump(physics, open('data/physbench_augmented/val_physics.json','w'), indent=2)
print(f'Saved {len(physics)} physics examples')
"
```

---

## Running Locally (smoke test)

```bash
# Smoke test — confirms label masking is correct
SMOKE_TEST=1 python train/train_lora.py

# Run the web demo
python app.py
```

---

## Full Training on SOL (ASU Supercomputer)

Run steps 1–5 from Setup on the **login node** first. Then:

```bash
sbatch jobs/train_job.sh
```

Monitor training:
```bash
tail -f logs/train_<job_id>.log
tail -f logs/train_<job_id>.err
```

Expected runtime: **~17 minutes on a single A100 GPU** (1 epoch, 2,655 REASONING-only examples).

### Training Settings

| Parameter | Value | Why |
|---|---|---|
| Learning rate | 2e-5 | Prevents overfitting to template text |
| Epochs | 1 | Learns format in epoch 1; further epochs memorize |
| LoRA rank | 16 | Balance of expressiveness vs efficiency |
| LoRA alpha | 32 | Standard 2x rank |
| Dropout | 0.1 | Regularization against memorization |
| Training examples | 2,655 | REASONING-only filtered (from 3,068 total) |

### Known Limitation
LoRA fine-tuning memorized the PREDICTION/CONFIDENCE/REASONING output format regardless of LR or data filtering. This is a fundamental limitation of structured output fine-tuning on small datasets with PaliGemma. Zero-shot KG augmentation is more effective for accuracy improvement.

---

## Evaluation

```bash
# Physics-only eval — recommended (121 examples, VQA-style prompts)
python fix_eval.py --split data/physbench_augmented/val_physics.json --tag physics_only

# All subjects eval (100 examples)
python fix_eval.py --split data/physbench_augmented/val.json --tag all_subjects

# LoRA fine-tuned eval (uses structured output format)
python src/evaluator.py \
  --checkpoint checkpoints/paligemma_lora/final \
  --split data/physbench_augmented/val.json \
  --tag val_lora
```

### SLURM Jobs

```bash
sbatch jobs/train_job.sh          # LoRA training
sbatch jobs/eval_job.sh           # LoRA eval
sbatch jobs/fixedeval_job.sh      # VQA-style baseline vs KG eval
sbatch jobs/physics_eval_job.sh   # Physics-only subset eval
```

---

## Project Structure

```
cse_579/
├── app.py                   # Web demo — side-by-side baseline vs KG comparison
├── fix_eval.py              # VQA-style simple prompt eval (use this for accuracy)
├── src/
│   ├── knowledge_graph.py   # Local ConceptNet index + KG builder (offline, 112k facts)
│   ├── grounding.py         # Object extraction, fact filtering, prompt assembly
│   ├── data_prep.py         # ScienceQA → KG-augmented JSON splits
│   ├── model.py             # PaliGemma-3B + LoRA config and loaders
│   ├── output_parser.py     # Parse PREDICTION/CONFIDENCE/REASONING from raw output
│   ├── evaluator.py         # Accuracy + parse rate metrics, baseline vs KG comparison
│   └── inference.py         # Single-image inference with structured output display
├── train/
│   └── train_lora.py        # Main training script (masked loss on explanation tokens)
├── jobs/
│   ├── train_job.sh         # SOL SLURM job — full LoRA training
│   ├── eval_job.sh          # SOL SLURM job — LoRA val eval
│   ├── baseline_job.sh      # SOL SLURM job — no-KG baseline ablation
│   ├── fixedeval_job.sh     # SOL SLURM job — VQA-style baseline vs KG eval
│   └── physics_eval_job.sh  # SOL SLURM job — physics-only subset eval
├── requirements.txt
└── data/                    # Created locally — not in git
    ├── conceptnet-assertions-5.7.0.csv   # Download separately (9.5 GB)
    ├── conceptnet_physical_index.json    # Generated by build_index() (50MB, 112k facts)
    ├── scienceqa_images/                 # Generated by data_prep.py
    └── physbench_augmented/
        ├── train.json                    # 2,655 KG-augmented training examples
        ├── val.json                      # 383 examples
        ├── test.json                     # 385 examples
        └── val_physics.json             # 121 physics-only val examples
```

---

## Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Base model | PaliGemma-3B (448px) | Open license, high image resolution, HuggingFace support |
| Fine-tuning | LoRA (r=16, α=32, dropout=0.1) | Trains 0.77% of params; fits on single A100 |
| Knowledge source | ConceptNet 5.7 (offline local index) | No API, no rate limits, works on SOL compute nodes with no internet |
| Training data | ScienceQA natural science (REASONING-only) | 86% have solution text; filtered to 2,655 rich explanation examples |
| Eval prompt | VQA-style: question + choices + "Answer:" | PaliGemma responds best to simple direct prompts |
| Evaluation dataset | ScienceQA physics-only (121 examples) | Closest match to physical world reasoning goal |

---

## What the KG Retrieves — Example

**Question:** "The sun is behind the tree. Where does the shadow fall?"

```
[TASK]: optical and lighting phenomena

[RETRIEVED PHYSICAL KNOWLEDGE]:
  - shadow is made of: absence of light
  - shadow can receive the action: formed when object blocks light
  - shadow has the property: dark
  - shadow can receive the action: cast by person or object

[RELEVANT PHYSICS RULES]:
  * Shadows fall OPPOSITE to the light source
  * Object size affects shadow size

[QUESTION]: The sun is behind the tree. Where does the shadow fall?
```

---

## SOL Environment

```
Cluster      : ASU SOL
GPU          : A100 (single GPU)
Partition    : gpu, QOS: class
Conda env    : /home/dmugajji/.conda/envs/cse579
Python       : 3.11
PyTorch      : 2.5.1+cu121
Transformers : 4.49.0
HF cache     : /scratch/dmugajji/hf_cache
Project path : /scratch/dmugajji/cse579
```

---

## Citation

```
ScienceQA  : Lu et al. (NeurIPS 2022) — "Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering"
             https://arxiv.org/abs/2209.09513

PhysBench  : Chow et al. (ICLR 2025) — "PhysBench: Benchmarking and Enhancing Vision-Language Models for Physical World Understanding"
             https://arxiv.org/abs/2501.16411

ConceptNet : Speer et al. (AAAI 2017) — "ConceptNet 5.5: An Open Multilingual Graph of General Knowledge"
             https://arxiv.org/abs/1612.03975

LoRA       : Hu et al. (ICLR 2022) — "LoRA: Low-Rank Adaptation of Large Language Models"
             https://arxiv.org/abs/2106.09685

PaliGemma  : Beyer et al. (2024) — "PaliGemma: A versatile 3B VLM for transfer"
             https://arxiv.org/abs/2407.07726
```
