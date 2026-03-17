#!/bin/bash
#SBATCH --job-name=cse579_lora
#SBATCH --output=logs/train_%j.log
#SBATCH --error=logs/train_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=YOUR_ASURITE@asu.edu

# ── Pre-flight checklist (run these on the LOGIN NODE before submitting) ──────
#
# 1. Build conda env and install deps (once):
#      conda create -n cse579 python=3.11
#      conda activate cse579
#      pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu121
#      pip install -r requirements.txt
#
# 2. Pre-download HuggingFace models (once, needs internet on login node):
#      HF_HOME=/scratch/$USER/hf_cache python -c "
#        from transformers import AutoProcessor, AutoModelForImageTextToText
#        AutoProcessor.from_pretrained('google/paligemma-3b-pt-448')
#        AutoModelForImageTextToText.from_pretrained('google/paligemma-3b-pt-448')
#      "
#
# 3. Pre-download SentenceTransformer (once):
#      SENTENCE_TRANSFORMERS_HOME=/scratch/$USER/st_cache python -c "
#        from sentence_transformers import SentenceTransformer
#        SentenceTransformer('all-MiniLM-L6-v2')
#      "
#
# 4. Build ConceptNet index (once, ~5 min, CPU only):
#      python -c "from src.knowledge_graph import build_index; build_index()"
#
# 5. Run data prep (once, ~20-30 min, CPU only):
#      python src/data_prep.py
#
# After all 5 steps succeed on the login node, submit this job:
#      sbatch jobs/train_job.sh
# ─────────────────────────────────────────────────────────────────────────────

# ── Environment ───────────────────────────────────────────────────────────────
module purge
module load cuda/12.1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate cse579

cd $SLURM_SUBMIT_DIR

# ── Sanity check — fail fast if env is broken ─────────────────────────────────
# FIX CRIT: do NOT pip install inside the GPU job.
# If this check fails, fix the env on the login node and resubmit.
python -c "import torch, transformers, peft, datasets" || {
    echo "[ERROR] Python env is missing required packages."
    echo "        Run: pip install -r requirements.txt on the login node first."
    exit 1
}

echo "========================================"
echo "  Job ID     : $SLURM_JOB_ID"
echo "  Node       : $SLURMD_NODENAME"
echo "  GPUs       : $CUDA_VISIBLE_DEVICES"
echo "  Python     : $(which python)"
echo "  Torch      : $(python -c 'import torch; print(torch.__version__)')"
echo "  CUDA avail : $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "  BF16 avail : $(python -c 'import torch; print(torch.cuda.is_bf16_supported())')"
echo "========================================"

# ── Paths & Environment Variables ─────────────────────────────────────────────
export PYTHONPATH=$SLURM_SUBMIT_DIR:$PYTHONPATH

# Load secrets from .env (HF_TOKEN, WANDB_API_KEY, etc.)
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# HuggingFace cache — always point to scratch, never home dir (10-20GB quota)
export HF_HOME=/scratch/$USER/hf_cache
export TRANSFORMERS_CACHE=/scratch/$USER/hf_cache
export HF_DATASETS_CACHE=/scratch/$USER/hf_cache

# SentenceTransformer cache — also on scratch
# FIX WARN 1: was missing, causing downloads to home dir and hitting quota
export SENTENCE_TRANSFORMERS_HOME=/scratch/$USER/st_cache

# ConceptNet CSV — if stored on scratch rather than project dir, set this
# FIX WARN 4 (from knowledge_graph.py): allows overriding the hardcoded path
export CONCEPTNET_CSV=${CONCEPTNET_CSV:-data/conceptnet-assertions-5.7.0.csv}

# wandb — MUST be offline on compute nodes (no internet access)
# FIX BUG 1: was missing, causing wandb to hang or crash mid-training
export WANDB_MODE=offline
export WANDB_PROJECT="cse579-vlm-lora"
export WANDB_RUN_NAME="paligemma_lora_$SLURM_JOB_ID"

# Tokenizer parallelism warning suppression
export TOKENIZERS_PARALLELISM=false

# Dataloader workers — use 4 on SOL (0 is only for local debug)
# FIX BUG 6 (from train_lora.py): read by dataloader_num_workers
export DATALOADER_WORKERS=4

# ── Create Required Dirs ──────────────────────────────────────────────────────
mkdir -p logs
mkdir -p checkpoints/paligemma_lora
mkdir -p data/results
mkdir -p /scratch/$USER/hf_cache
mkdir -p /scratch/$USER/st_cache

# ── Guard: verify preprocessed data exists ───────────────────────────────────
# data_prep.py must be run on the login node BEFORE submitting this job.
# FIX BUG 2/3: removed data_prep from GPU job — it uses no GPU and takes
# 20-30 min of billed GPU time unnecessarily.
if [ ! -f data/physbench_augmented/train.json ]; then
    echo "[ERROR] data/physbench_augmented/train.json not found."
    echo "        Run: python src/data_prep.py on the login node first."
    exit 1
fi

# Guard: verify ConceptNet index exists
# FIX BUG 3: removed index build from GPU job — it scans a 9.5GB CSV
# and uses no GPU. Run once on the login node.
if [ ! -f data/conceptnet_physical_index.json ]; then
    echo "[ERROR] data/conceptnet_physical_index.json not found."
    echo "        Run: python -c 'from src.knowledge_graph import build_index; build_index()'"
    echo "        on the login node first."
    exit 1
fi

echo "All pre-flight checks passed. Starting training..."

# ── Train ─────────────────────────────────────────────────────────────────────
python train/train_lora.py

echo "========================================"
echo "  Job $SLURM_JOB_ID complete!"
echo "========================================"

# ── Post-training: sync wandb run to cloud (optional) ────────────────────────
# Uncomment after job completes if you want to upload to wandb dashboard:
# wandb sync wandb/offline-run-*