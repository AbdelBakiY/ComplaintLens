import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "complaintlens" / "ingestion"))
sys.path.insert(0, str(ROOT / "src" / "complaintlens" / "preprocessing"))
sys.path.insert(0, str(ROOT / "src" / "complaintlens" / "features"))
