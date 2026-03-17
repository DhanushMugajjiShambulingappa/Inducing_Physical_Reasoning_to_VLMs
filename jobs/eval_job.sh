#!/bin/bash
#SBATCH --job-name=cse579_eval
#SBATCH --output=logs/eval_%j.log
#SBATCH --error=logs/eval_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=YOUR_ASURITE@asu.edu

# ── Usage ─────────────────────────────────────────────────────────────────────
# Run evaluation on a specific checkpoint and split.
#
# Submit:
#   sbatch jobs/eval_job.sh
#
# Outputs saved to: data/results/
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load cuda/12.1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate cse579

cd $SLURM_SUBMIT_DIR

# Sanity check
python -c "import torch, transformers, peft" || { echo "[ERROR] env not ready"; exit 1; }

echo "========================================"
echo "  Job ID  : $SLURM_JOB_ID"
echo "  Node    : $SLURMD_NODENAME"
echo "  GPUs    : $CUDA_VISIBLE_DEVICES"
echo "========================================"

export PYTHONPATH=$SLURM_SUBMIT_DIR:$PYTHONPATH
export HF_HOME=/scratch/$USER/hf_cache
export TRANSFORMERS_CACHE=/scratch/$USER/hf_cache
export SENTENCE_TRANSFORMERS_HOME=/scratch/$USER/st_cache
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false

mkdir -p logs data/results

CHECKPOINT="checkpoints/paligemma_lora/final"

# ── 1. Val split evaluation (KG-augmented, with ground truth) ─────────────────
echo "Running val split evaluation..."
python src/evaluator.py \
  --checkpoint $CHECKPOINT \
  --split data/physbench_augmented/val.json \
  --tag val_lora

# ── 2. Baseline comparison on val (no-KG vs KG) ──────────────────────────────
echo "Running baseline vs KG comparison..."
python src/evaluator.py \
  --checkpoint $CHECKPOINT \
  --split data/physbench_augmented/val.json \
  --mode comparison \
  --tag val_comparison

# ── 3. PhysBench zero-shot eval ───────────────────────────────────────────────
echo "Running PhysBench zero-shot eval..."
python eval_physbench.py \
  --checkpoint $CHECKPOINT \
  --tag physbench_lora

echo "========================================"
echo "  Eval job $SLURM_JOB_ID complete!"
echo "  Results saved to data/results/"
echo "========================================"