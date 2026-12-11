"""Evaluate aligned ground-truth and predicted box pairs from a JSON fixture."""

import argparse
import json
from pathlib import Path

from detection.metrics import mean_iou


def evaluate(path: Path) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    pairs = [(row["ground_truth"], row["prediction"]) for row in payload["pairs"]]
    return mean_iou(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    print(f"Mean IoU: {evaluate(parser.parse_args().fixture):.4f}")
