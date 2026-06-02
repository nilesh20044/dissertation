#!/bin/bash
#SBATCH --job-name=gr_benchmark
#SBATCH --partition=gpu          # Maxwell GPU partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8        # 8 cores for parallel episodes
#SBATCH --mem=16G
#SBATCH --time=08:00:00          # 8 hour wall time
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_ABDN_EMAIL@abdn.ac.uk

# ============================================================
# Goal Recognition Benchmark — Maxwell HPC Job Script
# University of Aberdeen, Maxwell Cluster
# ============================================================

echo "============================================================"
echo "Job:        $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "Node:       $SLURMD_NODENAME"
echo "CPUs:       $SLURM_CPUS_PER_TASK"
echo "Start:      $(date)"
echo "============================================================"

# Load Python module (Maxwell uses module system)
module load python/3.10.4

# Activate project virtualenv
cd $SLURM_SUBMIT_DIR
source venv/bin/activate

# Confirm environment
echo "Python:     $(python --version)"
echo "Working dir: $(pwd)"
echo ""

# Create output directories
mkdir -p results/plots results/tables hpc/logs

# ============================================================
# RUN: Large-scale benchmark (more episodes than local run)
# ============================================================
echo "Starting large-scale benchmark..."
python hpc/run_hpc_benchmark.py \
    --n_episodes 100 \
    --n_training 10000 \
    --seed 42 \
    --output_dir results_hpc

echo ""
echo "============================================================"
echo "Job complete: $(date)"
echo "Results in:   results_hpc/"
echo "============================================================"