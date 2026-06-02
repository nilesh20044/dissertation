# gr_benchmark/recognisers/landmark_jar.py
"""
Java JAR Landmark Recogniser
==============================
Calls the original goalrecognizer1.2.jar (Pereira, Oren & Meneguzzi 2020)
via subprocess. This gives EXACT original behaviour including:
  - PartialLandmarkGenerator (RPG-based, polynomial time)
  - Ordered landmark extraction with inference
  - All three modes: -goalcompletion, -uniqueness, -filter

The JAR runs the full algorithm. We parse its stdout to get results.
No approximation — this IS the paper's implementation.

Usage:
    from gr_benchmark.recognisers.landmark_jar import JARLandmarkRecogniser

    rec = JARLandmarkRecogniser(jar_path="goalrecognizer1.2.jar", mode="hgc")
    result = rec.recognise_tar(tar_path, true_goal_line)

Requirements:
    Java 8+ installed and on PATH
    goalrecognizer1.2.jar accessible

JAR interface (from GoalRecognizer.java):
    # Option 1: tar.bz2 file
    java -jar goalrecognizer1.2.jar -goalcompletion problem.tar.bz2 threshold

    # Option 2: separate files
    java -jar goalrecognizer1.2.jar -goalcompletion domain.pddl template.pddl
         hyps.dat obs.dat real_hyp.dat threshold
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path


# Map our mode names to JAR flags
_MODE_FLAG = {
    "hgc":    "-goalcompletion",
    "huniq":  "-uniqueness",
    "filter": "-filter",
}


class JARLandmarkRecogniser:
    """
    Wraps goalrecognizer1.2.jar as a Python recogniser.

    Calls the JAR via subprocess for each problem, parses stdout.
    Uses the original RPG-based PartialLandmarkGenerator — exact paper algorithm.

    Parameters
    ----------
    jar_path  : path to goalrecognizer1.2.jar
    mode      : 'hgc' | 'huniq' | 'filter'
    threshold : float (default 0.0)
    timeout   : subprocess timeout in seconds (default 60)
    """

    def __init__(self, jar_path: str, mode: str = "hgc",
                 threshold: float = 0.0, timeout: int = 60):
        if mode not in _MODE_FLAG:
            raise ValueError(f"mode must be one of {list(_MODE_FLAG)}, got {mode!r}")

        self.jar_path  = str(Path(jar_path).resolve())
        self.mode      = mode
        self.threshold = threshold
        self.timeout   = timeout
        self.name      = f"JAR-Landmark-{mode}"

        if not Path(self.jar_path).exists():
            raise FileNotFoundError(f"JAR not found: {self.jar_path}")
        if shutil.which("java") is None:
            raise RuntimeError("Java not found on PATH. Install Java 8+.")

    # ── Main entry point ──────────────────────────────────────────

    def recognise_tar(self, tar_path: str) -> dict:
        """
        Run the JAR on one .tar.bz2 problem file.

        Extracts the tar in Python (cross-platform) then calls the JAR
        using Option 2 (separate files). This avoids the JAR's internal
        Unix-only 'tar -jxvf' and 'rm -rf' shell commands which fail on Windows.

        Returns dict with keys:
            correct, spread, runtime_ms, n_goals, n_obs, scores, recognized
        """
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                # Extract tar in Python (works on Windows and Linux)
                with tarfile.open(tar_path, "r:bz2") as tf:
                    tf.extractall(tmpdir)

                tmpdir = Path(tmpdir)
                domain_f  = next(tmpdir.rglob("domain.pddl"),   None)
                problem_f = next(tmpdir.rglob("template.pddl"), None)
                hyps_f    = next(tmpdir.rglob("hyps.dat"),      None)
                obs_f     = next(tmpdir.rglob("obs.dat"),        None)
                real_f    = next(tmpdir.rglob("real_hyp.dat"),   None)

                if not all([domain_f, problem_f, hyps_f, obs_f, real_f]):
                    return {"correct": False, "spread": 0, "runtime_ms": 0,
                            "n_goals": 0, "n_obs": 0, "scores": {}, "recognized": [],
                            "error": "missing files in tar"}

                # Call JAR with Option 2 (separate files) — no Unix shell commands
                return self.recognise_files(
                    str(domain_f), str(problem_f), str(hyps_f),
                    str(obs_f), str(real_f)
                )
        except Exception as e:
            return {"correct": False, "spread": 0, "runtime_ms": 0,
                    "n_goals": 0, "n_obs": 0, "scores": {}, "recognized": [],
                    "error": str(e)}

    def recognise_files(self, domain_file: str, template_file: str,
                        hyps_file: str, obs_file: str,
                        real_hyp_file: str) -> dict:
        """
        Run the JAR with separate files (Option 2 from GoalRecognizer.java).
        Useful when you want to pass individual PDDL files.
        """
        flag = _MODE_FLAG[self.mode]
        cmd  = ["java", "-jar", self.jar_path, flag,
                str(Path(domain_file).resolve()),
                str(Path(template_file).resolve()),
                str(Path(hyps_file).resolve()),
                str(Path(obs_file).resolve()),
                str(Path(real_hyp_file).resolve()),
                str(self.threshold)]

        # Read real_hyp so filter mode can check correctness
        try:
            real_hyp_content = Path(real_hyp_file).read_text().strip()
        except Exception:
            real_hyp_content = None

        # Java (Recognizer.java Option 2) writes domain.pddl and
        # templateInitial.pddl to CWD then reads them back via relative paths.
        # Set cwd to the directory containing the extracted files so JAVAFF
        # reads the correct files and does not leave stale files in project root.
        jar_cwd = str(Path(domain_file).parent)
        t0 = time.time()
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=jar_cwd,
            )
            elapsed_ms = (time.time() - t0) * 1000
            return self._parse_output(result.stdout, elapsed_ms, real_hyp_content)
        except subprocess.TimeoutExpired:
            return {"correct": False, "spread": 0, "runtime_ms": self.timeout * 1000,
                    "n_goals": 0, "n_obs": 0, "scores": {}, "recognized": [],
                    "error": "timeout"}

    # ── Output parser (mirrors run_goalrecognizer.py parse_output) ─

    def _parse_output(self, stdout: str, elapsed_ms: float,
                       real_hyp: str = None) -> dict:
        """
        Parse JAR stdout into a structured result dict.

        hgc/huniq output:
            $> goal: score          per-goal scores
            $> Recognized goal(s) within the threshold θ:
            <?> Was the correct goal recognized correctly? true|false

        filter output (GoalRecognitionFilter.java — different format):
            $$$$$$$$$$ Filtered Goals $$$$$$$$$$$$
            $> goal: score          filtered goals only
            (no correctness line — filter is a preprocessing step)
        """
        scores:     dict[str, float] = {}
        recognized: list[str]        = []
        correct  = False
        n_obs    = 0

        # Count observations
        obs_match = re.search(r'# Observations:\s*\n((?:\s*>\$.*\n)*)', stdout)
        if obs_match:
            n_obs = len([l for l in obs_match.group(1).strip().splitlines()
                         if l.strip()])

        # Detect filter vs hgc/huniq by checking output structure
        is_filter = "Filtered Goals" in stdout

        if is_filter:
            # Filter: parse goals from "Filtered Goals" section
            in_filtered = False
            for line in stdout.splitlines():
                if "Filtered Goals" in line:
                    in_filtered = True
                    continue
                if in_filtered and line.strip().startswith("$>"):
                    m = re.match(r'\$>\s+(.+?)\s*:\s*([\d.]+)\s*$', line.strip())
                    if m:
                        goal_str = m.group(1).strip()
                        score    = float(m.group(2))
                        scores[goal_str]    = score
                        recognized.append(goal_str)
            # Correctness: did true goal survive filtering?
            # Compare by extracting and sorting fact atoms (format-independent)
            if real_hyp and recognized:
                def _fact_set(s):
                    atoms = re.findall(r'\(\s*(\w[\w\-]*(?:\s+\w+)*)\s*\)', s)
                    return frozenset(a.lower().replace(' ','') for a in atoms)
                real_facts = _fact_set(real_hyp)
                for g in recognized:
                    if _fact_set(g) == real_facts:
                        correct = True
                        break

        else:
            # hgc/huniq: parse all per-goal scores
            score_pattern = re.compile(
                r'^\$>\s+(\(.+?\))\s*:\s*([\d.]+)\s*$', re.MULTILINE)
            for m in score_pattern.finditer(stdout):
                goal_str = m.group(1).strip()
                score    = float(m.group(2))
                scores[goal_str] = score

            # Parse recognized goals after threshold section
            recog_section = re.search(
                r'\$> Recognized goal\(s\) within the threshold.*?\n((?:\$>.*\n)*)',
                stdout)
            if recog_section:
                for line in recog_section.group(1).splitlines():
                    line = line.strip()
                    if line.startswith("$>"):
                        m = re.match(r'\$>\s+(.+?)\s*(?::\s*[\d.]+)?$', line)
                        if m:
                            recognized.append(m.group(1).strip())

            # Correctness line
            correct_match = re.search(
                r'<\?> Was the correct goal recognized correctly\?\s*(true|false)',
                stdout, re.IGNORECASE)
            if correct_match:
                correct = correct_match.group(1).lower() == "true"

        return {
            "correct":    correct,
            "spread":     len(recognized),
            "runtime_ms": elapsed_ms,
            "n_goals":    len(scores),
            "n_obs":      n_obs,
            "scores":     scores,
            "recognized": recognized,
        }


# ── Batch experiment runner ────────────────────────────────────────

def run_jar_domain(domain_name: str, domain_dir: str,
                   jar_path: str,
                   modes: list[str] = None,
                   max_per_obs: int = 10,
                   threshold: float = 0.0,
                   timeout: int = 60) -> dict:
    """
    Run the JAR on all problems in a domain directory.

    Returns {mode: {obs_pct: {correct, total, spread, rt}}}
    """
    from collections import defaultdict

    modes   = modes or ["hgc", "huniq", "filter"]
    obs_dirs = {"10": 0.10, "30": 0.30, "50": 0.50, "70": 0.70, "100": 1.00}

    # Collect tar files per obs level
    by_obs: dict[float, list] = {}
    for dirname, obs_pct in obs_dirs.items():
        subdir = Path(domain_dir) / dirname
        if subdir.exists():
            tars = sorted(subdir.glob("*.tar.bz2"))[:max_per_obs]
            if tars:
                by_obs[obs_pct] = tars

    if not by_obs:
        return {}

    print(f"\n{'─'*55}\n  {domain_name}  (JAR — original RPG landmarks)\n{'─'*55}")
    n_files = sum(len(v) for v in by_obs.values())
    print(f"  {n_files} files across obs levels {sorted(by_obs)}")

    OBS_LEVELS = [0.10, 0.30, 0.50, 0.70, 1.00]
    out = {}

    for mode in modes:
        rec  = JARLandmarkRecogniser(jar_path, mode=mode,
                                     threshold=threshold, timeout=timeout)
        data = defaultdict(lambda: {"correct":0,"total":0,"spread":0.0,"rt":0.0,"n_obs":0,"n_hyps":0})
        t0   = time.time()

        for obs_pct, tars in sorted(by_obs.items()):
            for tar in tars:
                result = rec.recognise_tar(str(tar))
                if "error" not in result or result.get("n_goals", 0) > 0:
                    data[obs_pct]["correct"] += int(result["correct"])
                    data[obs_pct]["spread"]  += result["spread"]
                    data[obs_pct]["rt"]      += result["runtime_ms"]
                    data[obs_pct]["n_obs"]   += result.get("n_obs", 0)
                    data[obs_pct]["n_hyps"]  += result.get("n_goals", 0)
                data[obs_pct]["total"] += 1

        elapsed = time.time() - t0
        accs = []
        for obs in OBS_LEVELS:
            d = data.get(obs, {"correct":0,"total":0})
            accs.append(f"{d['correct']/d['total']:.2f}" if d["total"] else " — ")
        avg_c = sum(data[o]["correct"] for o in data)
        avg_t = sum(data[o]["total"]   for o in data)
        avg   = avg_c / max(avg_t, 1)
        print(f"  JAR-{mode:<6} " + "  ".join(accs) + f"   avg={avg:.2f}  ({elapsed:.1f}s)")
        out[mode] = data

    return out