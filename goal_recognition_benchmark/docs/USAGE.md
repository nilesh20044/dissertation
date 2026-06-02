# Usage

## CLI

```bash
# List available environments
gr-benchmark list-envs

# List available recognisers
gr-benchmark list-recognisers

# Check compatibility before running
gr-benchmark check --env FourRooms --recogniser Landmark-hgc

# Run a single experiment
gr-benchmark run --env FourRooms --recogniser GRAQL-KL --episodes 2000

# Run with custom settings and save results
gr-benchmark run \
  --env Hanoi \
  --recogniser Landmark-hgc \
  --episodes 1000 \
  --n-problems 20 \
  --obs 0.1,0.3,0.5,0.7,1.0 \
  --noise 0.0,0.1,0.15 \
  --output results/hanoi/

# Launch the web dashboard
gr-benchmark serve --port 8000
```

## Web dashboard

```bash
pip install -e ".[web]"
gr-benchmark serve
# Open http://localhost:8000
```

The dashboard lets you select environments and recognisers, configure parameters, and view live results with charts — no command line needed.

## Python API

```python
from gr_benchmark.environments import make_four_rooms, make_four_rooms_goals
from gr_benchmark.environments import ObservationGenerator
from gr_benchmark.recognisers  import GRAQLRecogniser, LandmarkRecogniser
from gr_benchmark.experiments.runner import ExperimentRunner
from gr_benchmark.metrics import compute_summary_table

# Build environment
env = make_four_rooms()
start, true_goal, goal_set = make_four_rooms_goals(env)

# Build recognisers
graql = GRAQLRecogniser(env, measure="kl", n_episodes=2000)
lm    = LandmarkRecogniser(env, mode="hgc")

# Run experiment
runner  = ExperimentRunner(env, [graql, lm], n_episodes=20)
results, _ = runner.run_and_report(start, true_goal, goal_set)

# Metrics
summary = compute_summary_table(results)
print(f"GRAQL-KL accuracy: {summary['accuracy']:.1%}")
```

## Available environments

| Name | Tier | States | Notes |
|---|---|---|---|
| GridOpen | 2 | 25 | 5×5 open grid |
| GridMaze | 2 | <25 | 5×5 with walls |
| BlocksWorld | 2 | variable | 3-block stacking |
| FourRooms | 2 | ~85 | 11×11 with 4 rooms |
| Hanoi | 2 | 27 | 3 disks, 3 pegs |
| FrozenLake | 1 | 12 | 4×4 deterministic |
| Taxi | 1 | 500 | pickup/dropoff |

## Pre-flight checking

```python
from gr_benchmark.capabilities import preflight_check, registry

# Check compatibility
errors = preflight_check("Landmark-hgc", "FrozenLake")
# → ❌ Landmark-hgc requires optimal_plan — FrozenLake is Tier 1

errors = preflight_check("GRAQL-KL", "FourRooms")
# → ✅ Compatible

# Describe an environment
registry.describe("FourRooms")

# List all
registry.list_all()
```