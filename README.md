# CSE 579 — Knowledge-Augmented VLM for Physical World Reasoning

Fine-tuning **PaliGemma-3B** with **LoRA** on physical world reasoning, augmented with **ConceptNet** knowledge graph facts injected at prompt time.

**Input:** Image + free-form physical world question  
**Output:** `PREDICTION` / `CONFIDENCE` / `REASONING` — a full structured explanation, not just A/B/C/D

> **What works right now (no GPU needed):** The full KG augmentation pipeline + web demo app run locally on any machine. Ask any physical world reasoning question, get ConceptNet facts + physics rules instantly.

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
KG-augmented prompt (retrieved facts + physics rules + question)
      ↓
PaliGemma-3B + LoRA adapters (fine-tuned on ScienceQA explanations)
      ↓
PREDICTION: The glass ball breaks
CONFIDENCE: 0.9
REASONING: Glass is brittle and shatters on impact. Rubber is elastic and rebounds.
```

### After Training (Full Pipeline)
Once LoRA training is complete, PaliGemma reads the image directly — detecting objects visually without needing them named in the question text.

---

## Web Demo App

Run the interactive demo locally — no GPU, no internet, no SOL required:

```bash
python app.py
```

Open `http://localhost:5001` in your browser. Features:
- Drag and drop any image
- Ask any physical world reasoning question
- See ConceptNet facts retrieved in real time
- See physics rules that fired
- View the full augmented prompt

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

---

## Running Locally (smoke test)

```bash
# 2-step smoke test — confirms label masking is correct (train_loss ~1.3)
SMOKE_TEST=1 python train/train_lora.py

# Single-image inference
python src/inference.py \
  --image data/scienceqa_images/scienceqa_00000.png \
  --question "What physical property does this material demonstrate?"

# Run the web demo
python app.py
```

---

## Full Training on SOL (ASU Supercomputer)

Run steps 1–4 from Setup on the **login node** first. Then:

```bash
sbatch jobs/train_job.sh
```

Monitor training:
```bash
tail -f logs/train_<job_id>.log
tail -f logs/train_<job_id>.err
```

Expected runtime: **~45 minutes on a single A100 GPU** (1 epoch, REASONING-only examples).

### Training Settings

| Parameter | Value | Why |
|---|---|---|
| Learning rate | 2e-5 | Prevents overfitting to template text |
| Epochs | 1 | Learns format in epoch 1; further epochs memorize |
| LoRA rank | 16 | Balance of expressiveness vs efficiency |
| LoRA alpha | 32 | Standard 2x rank |
| Dropout | 0.1 | Regularization against memorization |
| Training examples | ~2,555 | REASONING-only filtered (from 3,068 total) |

### Known Issue + Fix Applied
First training run (LR=2e-4, 3 epochs) caused overfitting — model memorized prompt template placeholders. Fix: LR reduced 10x, data filtered to REASONING-only examples, dropout increased to 0.1, reduced to 1 epoch.

---

## Evaluation

```bash
# Evaluate fine-tuned model on val split
python src/evaluator.py \
  --checkpoint checkpoints/paligemma_lora/final \
  --split data/physbench_augmented/val.json \
  --tag val_lora

# Baseline vs KG-augmented comparison
python src/evaluator.py \
  --checkpoint checkpoints/paligemma_lora/final \
  --split data/physbench_augmented/val.json \
  --mode comparison \
  --max_examples 50 \
  --tag val_comparison

# PhysBench zero-shot eval
python eval_physbench.py --checkpoint checkpoints/paligemma_lora/final
```

---

## Project Structure

```
cse_579/
├── app.py                   # Web demo — drag/drop image, ask question, get KG facts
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
│   ├── eval_job.sh          # SOL SLURM job — val eval + baseline comparison
│   └── baseline_job.sh      # SOL SLURM job — no-KG baseline ablation
├── eval_physbench.py        # PhysBench zero-shot evaluation
├── requirements.txt
└── data/                    # Created locally — not in git
    ├── conceptnet-assertions-5.7.0.csv   # Download separately (9.5 GB)
    ├── conceptnet_physical_index.json    # Generated by build_index() (50MB, 112k facts)
    ├── scienceqa_images/                 # Generated by data_prep.py
    └── physbench_augmented/
        ├── train.json                    # 3,068 KG-augmented training examples
        ├── val.json                      # 383 examples
        └── test.json                     # 385 examples
```

---

## Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Base model | PaliGemma-3B (448px) | Open license, high image resolution, HuggingFace support |
| Fine-tuning | LoRA (r=16, α=32, dropout=0.1) | Trains 0.77% of params; fits on single A100 |
| Knowledge source | ConceptNet 5.7 (offline local index) | No API, no rate limits, works on SOL compute nodes with no internet |
| Training data | ScienceQA natural science (REASONING-only) | 86% have solution text; filtered to ~2,555 rich explanation examples |
| Output format | PREDICTION + CONFIDENCE + REASONING | Richer than MCQ; enables explanation quality metrics |
| Loss masking | Token-search masking on target tokens | Model learns to generate explanations, not predict KG facts |
| LR schedule | Cosine decay with 50-step warmup | Prevents early loss collapse seen at LR=2e-4 |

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
PREDICTION: ...
CONFIDENCE: ...
REASONING: ...
```

---

## Questions This System Handles Best

- Material properties: "What property of glass causes it to break?"
- Functional affordances: "What is rubber used for?"
- Shadow and light: "Where does the shadow fall?"
- Heat conductivity: "Which heats faster — copper or plastic?"
- Floating and sinking: "Does wood float or sink in water?"
- Elasticity and bouncing: "Which ball bounces higher — rubber or glass?"

## Known Limitations

- No numerical reasoning (cannot compute forces, temperatures, speeds)
- No multi-step causal chains beyond 1-2 hops
- Sparse ConceptNet coverage for rare/scientific materials
- Chemistry and biology questions are out of scope
- Counterfactual/hypothetical reasoning not supported

---

## Results

| Condition | PhysBench Accuracy |
|---|---|
| Base PaliGemma-3B (zero-shot) | TBD |
| KG augmentation only (no fine-tune) | TBD |
| LoRA fine-tuning only (no KG) | TBD |
| KG + LoRA (full system) | TBD |

*To be filled after clean retrain + PhysBench eval completes on SOL.*

Projected targets from prior KG-RAG + LoRA literature:
- Base ~42% → KG only ~50% → LoRA only ~55% → KG + LoRA ~65%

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
ScienceQA  : Lu, Pan et al. (2022) — "Learn to Explain: Multimodal Reasoning via Thought Chains 
for Science Question Answering" — NeurIPS 2022
https://arxiv.org/abs/2209.09513
PhysBench  : Chow, Wei et al. (2025) — "PhysBench: Benchmarking and Enhancing Vision-Language 
Models for Physical World Understanding" — ICLR 2025
https://arxiv.org/abs/2501.16411
ConceptNet : Speer, Robyn, Joshua Chin, and Catherine Havasi (2017) — "ConceptNet 5.5: An Open 
Multilingual Graph of General Knowledge" — AAAI 2017
https://arxiv.org/abs/1612.03975
LoRA       : Hu, Edward J. et al. (2022) — "LoRA: Low-Rank Adaptation of Large Language Models" 
— ICLR 2022
https://arxiv.org/abs/2106.09685
PaliGemma  : Beyer, Lucas et al. (2024) — "PaliGemma: A versatile 3B VLM for transfer" 
— Google DeepMind, arXiv 2024
https://arxiv.org/abs/2407.07726
```