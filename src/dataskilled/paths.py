"""Path constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
PACKAGE_DIR = Path(__file__).parent
KNOWLEDGE_DIR = PACKAGE_DIR / "knowledge"
DATA_DIR = PROJECT_ROOT / "data"
