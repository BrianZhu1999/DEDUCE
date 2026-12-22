"""Discover a conservative scalar equation with a prescribed velocity profile."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transport"))
from discover import main


if __name__ == "__main__":
    main("a")
