# gr_benchmark/recognisers/__init__.py

from .landmark        import LandmarkRecogniser
from .graql           import GRAQLRecogniser
from .graql_variants  import GRAQLKLRecogniser, GRAQLDivPointRecogniser
from .random_baseline import RandomRecogniser

# JAR-based recogniser (requires Java + goalrecognizer1.2.jar)
try:
    from .landmark_jar import JARLandmarkRecogniser, run_jar_domain
    JAR_AVAILABLE = True
except Exception:
    JAR_AVAILABLE = False

from gr_benchmark.core.recogniser import (
    register_recogniser,
    get_recogniser,
    list_recognisers,
)

__all__ = [
    "LandmarkRecogniser",
    "GRAQLRecogniser",
    "GRAQLKLRecogniser",
    "GRAQLDivPointRecogniser",
    "RandomRecogniser",
    "JARLandmarkRecogniser",
    "JAR_AVAILABLE",
    "register_recogniser",
    "get_recogniser",
    "list_recognisers",
]