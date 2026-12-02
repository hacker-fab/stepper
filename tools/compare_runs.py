"""Compare tiling runs side by side: python tools/compare_runs.py RUN_A RUN_B [...] [--csv out.csv].
The code is src/lib/run_compare.py (the Map + Tiling tab's calibration A/B test uses it too)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from lib.run_compare import *  # noqa: E402,F401,F403  (read_run, summary_rows, tile_rows, markdown, main)
from lib.run_compare import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
