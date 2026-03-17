# CSE 579 — VLM + Knowledge Graph for Physical Reasoning

## Setup
pip install -r requirements.txt

## Pipeline
1. python src/data_prep.py        — build augmented dataset
2. python train/train_lora.py     — fine-tune PaliGemma-3B with LoRA
3. python src/inference.py --split data/physbench_augmented/val.json --tag val_final

## Results
(fill after training)
