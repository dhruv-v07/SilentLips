import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIPFLOW = ROOT / "third_party" / "lipflow"
MODELS = ROOT / "models"

# Lipflow is not a pip package: make `import lipflow` find the pinned copy.
if str(LIPFLOW) not in sys.path:
    sys.path.insert(0, str(LIPFLOW))
