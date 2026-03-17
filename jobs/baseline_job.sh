#!/bin/bash
#SBATCH --job-name=cse579_baseline
#SBATCH --output=logs/baseline_%j.log
#SBATCH --error=logs/baseline_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=YOUR_ASURITE@asu.edu

# ── Usage ─────────────────────────────────────────────────────────────────────
# Runs the no-KG baseline evaluation for ablation comparison.
# Evaluates the BASE model (no LoRA) with plain prompts (no KG facts).
# Run AFTER train_job.sh completes.
#
# Submit:
#   sbatch jobs/baseline_job.sh
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load cuda/12.1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate cse579

cd $SLURM_SUBMIT_DIR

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

# ── Baseline: base model, no KG, no LoRA ─────────────────────────────────────
# Uses evaluator comparison mode with no checkpoint = base model
# The comparison mode runs both plain prompt and KG-augmented side by side,
# giving us the clean KG delta on the same base model.
echo "Running no-KG baseline (base model, plain prompts)..."
python src/evaluator.py \
  --split data/physbench_augmented/val.json \
  --mode comparison \
  --tag baseline_no_lora

# ── PhysBench: base model zero-shot ──────────────────────────────────────────
echo "Running PhysBench baseline (base model, zero-shot)..."
python eval_physbench.py \
  --tag physbench_baseline

echo "========================================"
echo "  Baseline job $SLURM_JOB_ID complete!"
echo "  Results saved to data/results/"
echo "========================================"