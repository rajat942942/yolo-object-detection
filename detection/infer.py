"""Optional Ultralytics YOLO inference adapter."""

import argparse
from pathlib import Path


def run(weights: Path, source: Path) -> None:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Inference requires optional dependencies; install requirements-yolo.txt"
        ) from exc
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    if not source.exists():
        raise FileNotFoundError(f"Input source not found: {source}")
    YOLO(str(weights)).predict(source=str(source), save=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    run(args.weights, args.source)
