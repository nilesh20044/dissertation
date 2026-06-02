# gr_benchmark/extractors/jar.py
"""
JAR-based landmark extractor — exact Paper 1 results.

Wraps goalrecognizer1.2.jar subprocess.
Requires Java and a PDDL problem tar.bz2 file.
Returns landmark sets parsed from JAR output.

For JARExtractor the 'env' parameter is ignored — the JAR reads
PDDL files directly. Use with JARLandmarkRecogniser instead,
which handles the full tar.bz2 → JAR → parse pipeline.
"""
import subprocess
import os
import tarfile
import tempfile
import re
from pathlib import Path
from gr_benchmark.extractors.base import LandmarkExtractor, LandmarkSet


class JARExtractor(LandmarkExtractor):
    """
    Calls goalrecognizer1.2.jar and parses landmark output.

    Parameters
    ----------
    jar_path  : path to goalrecognizer1.2.jar
    threshold : float threshold passed to JAR (default 0.0)
    mode      : 'goalcompletion' | 'uniqueness' | 'filter'
    """

    def __init__(self,
                 jar_path:  str   = "goalrecognizer1.2.jar",
                 threshold: float = 0.0,
                 mode:      str   = "goalcompletion"):
        self.jar_path  = str(Path(jar_path).resolve())
        self.threshold = threshold
        self.mode      = mode

    @property
    def name(self) -> str:
        return "JAR"

    def extract(self, env, initial_state, goal, all_goals: list) -> LandmarkSet:
        """
        JAR extractor does not extract for a single goal in isolation.
        Landmark extraction is handled internally by JARLandmarkRecogniser.
        This method raises NotImplementedError to signal that callers
        should use JARLandmarkRecogniser directly.
        """
        raise NotImplementedError(
            "JARExtractor does not support per-goal extraction. "
            "Use JARLandmarkRecogniser (landmark_jar.py) instead, "
            "which runs the full JAR pipeline on a tar.bz2 problem file."
        )

    def run_on_tarball(self, tar_path: str, threshold: float = None) -> dict:
        """
        Run the JAR on a problem tar.bz2 file.

        Parameters
        ----------
        tar_path  : path to the tar.bz2 problem file
        threshold : override threshold (default: self.threshold)

        Returns
        -------
        dict with keys:
          'correct'       : bool
          'recognised'    : list[str] — recognised goal strings
          'scores'        : dict[str, float] — {goal: score}
          'raw_output'    : str — full JAR stdout
        """
        theta = threshold if threshold is not None else self.threshold
        tar_abs = str(Path(tar_path).resolve())

        # Extract to temp dir
        tmpdir = tempfile.mkdtemp()
        with tarfile.open(tar_abs) as tf:
            tf.extractall(tmpdir)

        domain_f  = os.path.join(tmpdir, "domain.pddl")
        template_f = os.path.join(tmpdir, "template.pddl")
        hyps_f    = os.path.join(tmpdir, "hyps.dat")
        obs_f     = os.path.join(tmpdir, "obs.dat")
        real_f    = os.path.join(tmpdir, "real_hyp.dat")

        cmd = [
            "java", "-jar", self.jar_path,
            f"-{self.mode}",
            domain_f, template_f, hyps_f, obs_f, real_f,
            str(theta)
        ]

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60,
                cwd=tmpdir
            )
            output = result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            output = "TIMEOUT"
        except FileNotFoundError:
            output = "JAR_NOT_FOUND"

        return self._parse_jar_output(output)

    @staticmethod
    def _parse_jar_output(output: str) -> dict:
        """Parse JAR stdout to extract scores and recognition result."""
        correct_match = re.search(
            r'Was the correct goal recognized correctly\?\s*(true|false)', output)
        correct = correct_match.group(1) == 'true' if correct_match else False

        # Parse scores: "$> (and ...): 0.75"
        score_matches = re.findall(r'\$>\s*(.*?):\s*([\d.]+)\s*$', output,
                                   re.MULTILINE)
        scores = {goal.strip(): float(score)
                  for goal, score in score_matches
                  if 'Recognized goal' not in goal}

        # Parse recognised goals (after threshold line)
        recognised = []
        in_recognised = False
        for line in output.splitlines():
            if 'Recognized goal(s) within the threshold' in line:
                in_recognised = True
                continue
            if in_recognised and line.strip().startswith('$>'):
                m = re.match(r'\$>\s*(.*?):\s*[\d.]+', line)
                if m:
                    recognised.append(m.group(1).strip())

        return {
            'correct':    correct,
            'recognised': recognised,
            'scores':     scores,
            'raw_output': output,
        }