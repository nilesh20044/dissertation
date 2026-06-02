# Installation

## Requirements

- Python 3.10 or 3.11
- pip

## Standard install

```bash
git clone https://github.com/nileshkujur/goal-recognition-benchmark
cd goal-recognition-benchmark
pip install -e .
```

This installs the core benchmark with GridOpen, GridMaze, BlocksWorld, FourRooms, Hanoi, FrozenLake, and Taxi — no extra dependencies needed.

## Optional extras

```bash
# Web dashboard (http://localhost:8000)
pip install -e ".[web]"

# MiniGrid (paper's primary domain)
pip install -e ".[minigrid]"

# Development tools (pytest, ruff, mypy)
pip install -e ".[dev]"

# Everything
pip install -e ".[all]"
```

## Verify install

```bash
python -m pytest tests/ -q   # should show all tests passing
gr-benchmark list-envs        # should show 7+ environments
```

## Windows (PowerShell)

```powershell
git clone https://github.com/nileshkujur/goal-recognition-benchmark
cd goal-recognition-benchmark
python -m venv venv
venv\Scripts\Activate.ps1
pip install -e .
```

## Maxwell HPC (University of Aberdeen)

```bash
module load python/3.11
cd $SLURM_SUBMIT_DIR
python -m venv venv
source venv/bin/activate
pip install -e .
```

See `hpc/submit_benchmark.sh` for SLURM job submission.