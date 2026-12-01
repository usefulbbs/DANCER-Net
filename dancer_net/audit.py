"""Audit sample-disjoint cross-validation splits for DANCER-Net."""
import argparse
from pathlib import Path

import pandas as pd

from .data import (
    load_distance_frames,
    make_folds,
    split_overlap_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    frames = load_distance_frames(args.data_dir, args.seed)
    folds = make_folds(len(frames[5]), args.seed)
    report = pd.DataFrame(split_overlap_report(frames, folds))
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
