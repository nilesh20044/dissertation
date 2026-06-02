# gr_benchmark/config/schema.py
"""
YAML experiment configuration schema.

Usage:
  gr-benchmark run --config experiment.yaml
  gr-benchmark run --domain Blocks --recogniser Landmark --extractor RPG

YAML format:
  experiment:
    name: "Paper 1 replication"
    domain: Blocks                  # Blocks | GridOpen | GridMaze | Hanoi | FourRooms | SkGrid
    recogniser: Landmark            # Landmark | GRAQL | Random
    extractor: RPG                  # BFS | RPG | JAR  (Landmark only)
    mode: hgc                       # hgc | huniq | filter  (Landmark) | maxutil | kl | dp (GRAQL)
    threshold: 0.0
    episodes: 100
    obs_levels: [10, 30, 50, 70, 100]
    noise_rates: [0.0]
    seeds: [42]
    jar_path: goalrecognizer1.2.jar
    pddl_dataset: graql_aaai/goal-plan-recognition-dataset
    max_per_obs: 20
    out: results/
    plots: true
    plot_formats: [png, svg]

Multiple experiments in one file:
  experiments:
    - name: "hgc BFS"
      domain: Blocks
      recogniser: Landmark
      extractor: BFS
      mode: hgc
    - name: "hgc RPG"
      domain: Blocks
      recogniser: Landmark
      extractor: RPG
      mode: hgc
"""
from dataclasses import dataclass, field
from typing import List, Optional
import yaml
from pathlib import Path


@dataclass
class ExperimentConfig:
    name:         str            = "experiment"
    domain:       str            = "Blocks"
    recogniser:   str            = "Landmark"
    extractor:    str            = "BFS"          # BFS | RPG | JAR
    mode:         str            = "hgc"          # hgc | huniq | filter | maxutil | kl | dp
    threshold:    float          = 0.0
    episodes:     int            = 100
    obs_levels:   List[int]      = field(default_factory=lambda: [10, 30, 50, 70, 100])
    noise_rates:  List[float]    = field(default_factory=lambda: [0.0])
    seeds:        List[int]      = field(default_factory=lambda: [42])
    jar_path:     str            = "goalrecognizer1.2.jar"
    pddl_dataset: Optional[str]  = None
    max_per_obs:  int            = 20
    out:          str            = "results/"
    plots:        bool           = True
    plot_formats: List[str]      = field(default_factory=lambda: ["png"])

    # Validation maps
    VALID_DOMAINS      = {"Blocks", "GridOpen", "GridMaze", "Hanoi",
                          "FourRooms", "SkGrid", "PDDL-blocks-world",
                          "PDDL-easy-ipc-grid"}
    VALID_RECOGNISERS  = {"Landmark", "GRAQL", "Random"}
    VALID_EXTRACTORS   = {"BFS", "RPG", "JAR"}
    VALID_LM_MODES     = {"hgc", "huniq", "filter"}
    VALID_GRAQL_MODES  = {"maxutil", "kl", "dp"}

    def validate(self):
        errors = []
        if self.recogniser not in self.VALID_RECOGNISERS:
            errors.append(f"recogniser '{self.recogniser}' not in {self.VALID_RECOGNISERS}")
        if self.recogniser == "Landmark":
            if self.extractor not in self.VALID_EXTRACTORS:
                errors.append(f"extractor '{self.extractor}' not in {self.VALID_EXTRACTORS}")
            if self.mode not in self.VALID_LM_MODES:
                errors.append(f"Landmark mode '{self.mode}' not in {self.VALID_LM_MODES}")
        if self.recogniser == "GRAQL":
            if self.mode not in self.VALID_GRAQL_MODES:
                errors.append(f"GRAQL mode '{self.mode}' not in {self.VALID_GRAQL_MODES}")
        if self.extractor == "JAR" and not Path(self.jar_path).exists():
            errors.append(f"JAR not found: {self.jar_path}")
        if errors:
            raise ValueError("Config errors:\n  " + "\n  ".join(errors))
        return self


def load_config(path: str) -> List[ExperimentConfig]:
    """
    Load one or more ExperimentConfig from a YAML file.

    Supports both single experiment and list:
      experiment: {...}        → returns [ExperimentConfig]
      experiments: [{...},...] → returns [ExperimentConfig, ...]
    """
    raw = yaml.safe_load(Path(path).read_text())

    if "experiments" in raw:
        configs = raw["experiments"]
    elif "experiment" in raw:
        configs = [raw["experiment"]]
    else:
        configs = [raw]

    results = []
    for c in configs:
        cfg = ExperimentConfig(**{k: v for k, v in c.items()
                                  if k in ExperimentConfig.__dataclass_fields__})
        cfg.validate()
        results.append(cfg)
    return results


def config_to_yaml(cfg: ExperimentConfig) -> str:
    """Serialise an ExperimentConfig back to YAML string."""
    import dataclasses
    d = dataclasses.asdict(cfg)
    return yaml.dump({"experiment": d}, default_flow_style=False, sort_keys=False)