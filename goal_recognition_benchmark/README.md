# Goal Recognition Benchmark

A modular Python benchmarking library for Goal Recognition (GR) algorithms.
Implements and evaluates methods from the following papers:

- **Paper 1**: Pereira et al. 2020 — *Landmarks-Based Goal Recognition* (AIJ 279)
- **Paper 2**: Amado et al. 2022 — *GRAQL: Goal Recognition with Reinforcement Learning* (AAAI-22)
- **Paper 3**: Meneguzzi & Pereira 2021 — *A Survey on Goal Recognition as Planning* (IJCAI-21)
- **Paper 4**: Amado et al. 2024 — *Model-Free Goal Recognition* survey

> **Dissertation project** — Nilesh Kujur, University of Aberdeen, 2025/26

---

## Features

- **5 recognisers**: Landmark-hgc, Landmark-huniq, GRAQL-MaxUtil, GRAQL-KL, GRAQL-DivPoint
- **Random baseline** included in all experiments
- **4 domains**: Grid Navigation (open + maze), Blocks World, PDDLGym PDDL domains
- **Clean environment interface**: `GREnvironment` ABC — add new domains in minutes
- **Plugin registry**: new recognisers auto-discovered, no manual registration
- **Metrics**: accuracy, spread, runtime, early recognition, online recognition curves, noise robustness
- **Publication-quality plots** + CSV tables
- **Maxwell HPC scripts** (SLURM) for large-scale experiments
- **49 unit tests** + 31-check stress test — all passing

---

## Project Structure

```
goal_recognition_benchmark/
│
├── gr_benchmark/               # Core library
│   ├── core/                   # Abstract interfaces
│   │   ├── environment.py      # GREnvironment, PlanningEnvironment, MDPEnvironment ABCs
│   │   ├── recogniser.py       # Recogniser ABC + plugin registry + RecognitionResult
│   │   ├── observation.py      # Observation, ObservationSequence
│   │   └── problem.py          # GRProblem
│   │
│   ├── environments/           # Domain implementations
│   │   ├── grid_nav.py         # Grid Navigation (open + maze, 5×5)
│   │   ├── blocks_world.py     # Blocks World (3-block, 4-block)
│   │   ├── pure_grid.py        # Pure Python grid (no Gymnasium) — template for new envs
│   │   ├── pddlgym_bridge.py   # PDDLGym bridge (optional dependency)
│   │   └── obs_generator.py    # Observation generation + noise injection
│   │
│   ├── recognisers/            # Recognition algorithms
│   │   ├── landmark.py         # Landmark-hgc + Landmark-huniq (Paper 1)
│   │   ├── graql.py            # GRAQL-MaxUtil, KL, DivPoint (Paper 2)
│   │   ├── graql_variants.py   # GRAQLKLRecogniser, GRAQLDivPointRecogniser
│   │   └── random_baseline.py  # Random baseline (lower bound)
│   │
│   ├── metrics/                # Evaluation metrics
│   │   ├── accuracy.py         # compute_accuracy, spread, runtime, online curves
│   │   └── reporter.py         # BenchmarkReporter — plots + CSV export
│   │
│   └── experiments/            # Experiment runner
│       └── runner.py           # ExperimentRunner (tqdm progress, batch evaluation)
│
├── tests/                      # pytest test suite (49 tests)
│   ├── test_core/
│   ├── test_environments/
│   ├── test_metrics/
│   └── test_recognisers/
│
├── hpc/                        # Maxwell HPC scripts
│   ├── submit_benchmark.sh     # Single SLURM job
│   ├── array_job.sh            # Array job (10 seeds in parallel)
│   ├── run_hpc_benchmark.py    # Large-scale benchmark runner
│   └── combine_seeds.py        # Merge results across seeds
│
├── results/                    # Output directory (auto-created)
│   ├── plots/                  # PNG figures
│   └── tables/                 # CSV tables
│
├── run_full_benchmark.py       # Main 3-domain experiment
├── run_extended_benchmark.py   # 5-recogniser experiment
├── run_pddlgym_experiment.py   # PDDLGym experiment
├── stress_test.py              # 31-check correctness suite
└── README.md
```

---

## Installation

### Requirements

- Python 3.10+
- Windows / Linux / macOS

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/goal_recognition_benchmark.git
cd goal_recognition_benchmark

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/macOS)
source venv/bin/activate

# Install dependencies
pip install gymnasium numpy pandas matplotlib scipy tqdm pytest

# Install in editable mode
pip install -e .
```

### Optional: PDDLGym support

PDDLGym uses the legacy `gym` library — warnings are suppressed automatically.

```bash
pip install pddlgym pyyaml
```

---

## Quick Start

### Run the full 3-domain benchmark

```bash
python run_full_benchmark.py
```

Runs 3 recognisers × 3 domains × 15 conditions × 30 episodes = 4,050 recognitions.
Results saved to `results/plots/` and `results/tables/`.

Expected output (excerpt):
```
Domain          Recogniser      Accuracy  Spread  Runtime(ms)
Grid (Open)     GRAQL-maxutil   80.4%     1.40    0.13
Grid (Open)     Landmark-hgc    68.4%     1.04    0.72
Grid (Maze)     GRAQL-maxutil   86.0%     1.55    0.21
Blocks World    GRAQL-maxutil   100.0%    1.80    0.07
```

### Run all 5 recognisers

```bash
python run_extended_benchmark.py
```

### Run PDDLGym experiment (requires pddlgym)

```bash
python run_pddlgym_experiment.py
```

### Run tests

```bash
# Unit tests
pytest tests/ -v

# Stress test (correctness + ordering independence)
python stress_test.py
```

---

## Adding a New Environment

Subclass `PlanningEnvironment` (if you have a planner) or `GREnvironment` (model-free):

```python
from gr_benchmark.core.environment import PlanningEnvironment

class MyEnv(PlanningEnvironment):

    def get_all_states(self) -> list:
        # Return all reachable states
        ...

    def get_valid_actions(self, state) -> list:
        # Return list of valid action indices
        ...

    def transition(self, state, action: int):
        # Deterministic T(s, a) -> s'
        ...

    def is_goal(self, state, goal) -> bool:
        # Return True if state satisfies goal
        ...

    def optimal_plan(self, start, goal) -> list:
        # Return list of action indices (BFS, A*, PDDL planner, etc.)
        ...

    def get_landmarks(self, start, goal) -> list:
        # States on ALL optimal paths
        ...
```

That's all. Every existing recogniser works immediately with your new environment.
See `gr_benchmark/environments/pure_grid.py` for a complete reference implementation.

---

## Adding a New Recogniser

Subclass `Recogniser` and decorate with `@register_recogniser`:

```python
from gr_benchmark.core.recogniser import Recogniser, register_recogniser
from gr_benchmark.core.environment import GREnvironment

@register_recogniser
class MyRecogniser(Recogniser):

    REQUIRES = GREnvironment   # or PlanningEnvironment, or None

    def __init__(self, env):
        super().__init__(name="MyRecogniser")
        self.env = env

    def recognise(self, problem) -> RecognitionResult:
        # Score each goal
        scores = {str(g): my_scoring_function(g, problem)
                  for g in problem.goal_set}
        return self._build_result(problem, scores)
```

The recogniser is automatically available via the registry:

```python
from gr_benchmark.recognisers import list_recognisers, get_recogniser
print(list_recognisers())           # includes "MyRecogniser"
cls = get_recogniser("MyRecogniser")
```

---

## Adding an MDP Environment

For stochastic environments without a planner, subclass `MDPEnvironment`:

```python
from gr_benchmark.core.environment import MDPEnvironment

class MyMDPEnv(MDPEnvironment):

    def get_all_states(self): ...
    def get_valid_actions(self, state): ...
    def transition(self, state, action): ...     # use most likely next state
    def is_goal(self, state, goal): ...
    def transition_prob(self, state, action, next_state) -> float: ...
    def reward(self, state, action, next_state, goal) -> float: ...
```

GRAQL (model-free Q-learning) works directly with `MDPEnvironment`.
Landmark recogniser requires `PlanningEnvironment` — use a model-based approximation or skip it.

---

## Key Results

### 3-Domain Benchmark (30 episodes per condition)

| Domain       | Recogniser     | Accuracy | Spread | Runtime  |
|--------------|----------------|----------|--------|----------|
| Grid Open    | GRAQL-MaxUtil  | 80.4%    | 1.40   | 0.13ms   |
| Grid Open    | Landmark-hgc   | 68.4%    | 1.04   | 0.72ms   |
| Grid Open    | Landmark-huniq | 55.8%    | 1.01   | 0.63ms   |
| Grid Maze    | GRAQL-MaxUtil  | 86.0%    | 1.55   | 0.21ms   |
| Grid Maze    | Landmark-hgc   | 75.3%    | 1.11   | 0.46ms   |
| Blocks World | GRAQL-MaxUtil  | 100.0%   | 1.80   | 0.07ms   |
| Blocks World | Landmark-hgc   | 61.3%    | 1.00   | 0.83ms   |

### PDDLGym Blocks World

| Recogniser     | Accuracy | Runtime  |
|----------------|----------|----------|
| GRAQL-MaxUtil  | 100.0%   | 0.62ms   |
| Landmark-huniq | 74.7%    | 0.29ms   |
| Landmark-hgc   | 74.7%    | 189ms*   |
| Random         | 23.7%    | 0.06ms   |

*Landmark-hgc runtime on PDDLGym is high due to per-step BFS — known limitation, being optimised.

### Key Findings

- GRAQL-MaxUtil consistently outperforms Landmark methods by 5–15%
- GRAQL excels at low observability (10–30%) where landmarks fail
- Landmark methods catch up at high observability (70–100%)
- All methods beat the random baseline (23–25%) by a wide margin
- Maze domain gives stronger landmark performance than open grid (forced paths)
- GRAQL-KL achieves 88% — highest among all methods on open grid

---

## Maxwell HPC (University of Aberdeen)

### Setup on Maxwell

```bash
# SSH to Maxwell
ssh YOUR_STUDENT_ID@maxwell.abdn.ac.uk

# Transfer project
scp -r goal_recognition_benchmark YOUR_ID@maxwell.abdn.ac.uk:~/

# On Maxwell
module load python/3.10.4
cd ~/goal_recognition_benchmark
python -m venv venv
source venv/bin/activate
pip install gymnasium numpy pandas matplotlib scipy tqdm pytest
pip install -e .
```

### Submit jobs

```bash
# Update email in script first
nano hpc/submit_benchmark.sh

# Single job (all domains, 100 episodes)
sbatch hpc/submit_benchmark.sh

# Array job (10 seeds in parallel)
sbatch hpc/array_job.sh

# Monitor
squeue -u YOUR_STUDENT_ID

# Combine results after array job completes
python hpc/combine_seeds.py --results_dir results_hpc
```

---

## Limitations

- PDDLGym uses legacy `gym` library — deprecation warnings suppressed but dependency conflict exists
- Landmark-hgc runtime degrades on large PDDL domains (BFS per recognition call)
- GRAQL requires offline training — not suitable for online/real-time recognition without pre-training
- State space enumeration capped at 1000 states for PDDLGym — large domains need FastDownward planner
- Results vary across random seeds — run with `n_episodes >= 50` for stable estimates

---

## Citation

If you use this benchmark in your work, please cite the original papers:

```
Pereira et al. (2020). Landmarks-Based Goal Recognition. AIJ 279.
Amado et al. (2022). GRAQL. AAAI-22.
Meneguzzi & Pereira (2021). A Survey on Goal Recognition as Planning. IJCAI-21.
```

---

## License

MIT License — see `LICENSE` file.