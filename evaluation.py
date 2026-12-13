import argparse
import csv
import math
from pathlib import Path
from statistics import mean


METRICS = ("if_score_raw", "fdfr", "ism", "clip_i", "ssim")


def valid_noop(scores: dict[str, float]) -> bool:
    return (
        scores["if_score_raw"] <= -0.60
        and scores["ssim"] >= 0.62
        and scores["clip_i"] >= 0.78
        and scores["ism"] >= 0.30
        and scores["fdfr"] == 0
    )


def summarize(path: Path) -> dict[str, float]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(METRICS).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        for row in reader:
            scores = {name: float(row[name]) for name in METRICS}
            if not all(map(math.isfinite, scores.values())) or scores["fdfr"] not in (0, 1):
                raise ValueError(f"Invalid scores on line {reader.line_num}")
            rows.append(scores)
    if not rows:
        raise ValueError("Expected one row per edited output")

    averages = {name: mean(row[name] for row in rows) for name in METRICS}
    hits = sum(valid_noop(row) for row in rows)
    return {"count": len(rows), "valid": hits, "vnr": hits / len(rows), **averages}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize per-output portrait editing metrics.")
    parser.add_argument("scores", type=Path)
    results = summarize(parser.parse_args().scores)
    print(f"VNR: {results['vnr']:.2%} ({results['valid']}/{results['count']})")
    for metric in METRICS:
        print(f"{metric}: {results[metric]:.4f}")
