"""Generate Heat-2D N=128 pkl if missing."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.data import ensure_heat2d_n128_pkl

print("pkl at:", ensure_heat2d_n128_pkl())
