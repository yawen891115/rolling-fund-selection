#!/usr/bin/env python3
"""Run the whole experiment and write tables and figures to --out-dir (default: results/).

    python run_pipeline.py            # full run, 2019-2023 walk-forward (data through Sep 2023)
    python run_pipeline.py --end 2024-12-31   # use the later NAVs in data/raw too
    python run_pipeline.py --quick    # few Optuna trials, a few minutes: environment check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fundsel.config import Config  # noqa: E402
from fundsel.pipeline import run  # noqa: E402

METHODS = ["pca", "ae", "rf", "raw"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="few Optuna trials, for a fast smoke run")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--raw-dir", default=None, help="folder with the raw data (default: data/raw)")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--end", default=None, help="last day of data to use (default: Config.holdout_end)")
    args = ap.parse_args()

    cfg = Config(out_dir=args.out_dir, methods=tuple(args.methods))
    if args.raw_dir:
        cfg.raw_dir = args.raw_dir
    if args.end:
        cfg.holdout_end = args.end
    if args.quick:
        cfg.lgbm_trials, cfg.ae_trials, cfg.ae_epochs = 5, 2, 60
    run(cfg)


if __name__ == "__main__":
    main()
