"""Run an offline KAEL experiment with a simulated oracle and export the selected rows."""
import argparse
import csv
import json
from pathlib import Path

import torch

from inputs import load_candidates
from model import select


def evaluate(folder, detectors, k, budget, ridge=None, alpha=100.0,
             device="cpu", pair_fallback=False, output=None):
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable, choose --device cpu")
    data = load_candidates(folder, detectors, k)
    selected, queries, penalties = select(
        torch.as_tensor(data.vectors, device=device), data.rankings,
        data.labels.__getitem__, k, budget, ridge, alpha, pair_fallback)
    # Score the frozen result only now. Application labels never enter select().
    hits = sum(data.labels[e.candidate] for e in selected)
    counts = {stage: sum(e.phase == stage for e in selected)
              for stage in ("initialization", "training", "application")}
    summary = {
        "top_k": k, "queries": len(queries), "errors_found_by_queries": sum(
            e.feedback for e in queries), "selected_by_phase": counts,
        "true_errors": hits, "precision_at_k": hits / k,
        "base_error_fraction_at_k": {
            name: sum(data.labels[i] for i in rows) / len(rows)
            for name, rows in zip(detectors, data.rankings)
        },
        "repeated_rows_at_k": {
            name: len(rows) - len(set(rows))
            for name, rows in zip(detectors, data.rankings)
        },
        "ridge": dict(zip(detectors, penalties)),
        "unique_candidates": len(data.vectors),
        "dimensions": data.vectors.shape[1], "device": device,
    }
    if output is not None:
        output.mkdir(exist_ok=True, parents=True)
        for name, decisions in (("selected", selected), ("queries", queries)):
            with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(("dictionary_row", "phase", "detector", "ucb", "query_label"))
                for e in decisions:
                    detector = detectors[e.detector] if e.detector is not None else "overlap"
                    writer.writerow((data.rows[e.candidate], e.phase, detector, e.score, e.feedback))
        (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n",
                                              encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("UMLSdata"),
                        help="directory with dictionary.csv and ranked detector files")
    parser.add_argument("--detectors", nargs="+", default=["complex", "transe", "ckrl", "kgttm"],
                        help="ordered ranking file names without .txt")
    parser.add_argument("--top-k", type=int, default=65,
                        help="top rows per arm and final output size")
    parser.add_argument("--budget", type=int, help="total oracle queries, default floor(K/2)")
    parser.add_argument("--ridge", type=float, help="fixed positive ridge penalty; default CV")
    parser.add_argument("--alpha", type=float, default=100.0, help="UCB exploration factor")
    parser.add_argument("--pair-fallback", action="store_true",
                        help="initialize with first-two overlap if all-arm overlap is empty")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    budget = args.top_k // 2 if args.budget is None else args.budget
    try:
        result = evaluate(args.data, args.detectors, args.top_k, budget, args.ridge,
                          args.alpha, args.device, args.pair_fallback, args.output)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
