"""Read the authors' ranking files in a shared embedding space."""
import csv
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np


@dataclass
class Candidates:
    vectors: np.ndarray
    labels: list[int]
    rows: list[int]
    rankings: list[list[int]]


def embedding(values, width, path, line):
    try:
        x = np.asarray(values, dtype="<f8")
    except ValueError as exc:
        raise ValueError(f"{path}:{line}: expected a numeric embedding") from exc
    if len(x) != width or not np.isfinite(x).all():
        raise ValueError(f"{path}:{line}: expected {width} finite coordinates")
    x[x == 0] = 0  # Canonicalize signed zero for exact vector matching.
    return x


def load_candidates(folder: Path, detectors: list[str], k: int) -> Candidates:
    if len({name.casefold() for name in detectors}) != len(detectors) or len(detectors) < 2:
        raise ValueError("specify at least two distinct detector names")
    if k <= 0:
        raise ValueError("top-k must be positive")
    source = folder / "dictionary.csv"
    vectors, rankings, indices = [], [], {}
    classes = {"anomaly": 1, "nominal": 0, "0": 0, "1": 1}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.reader(stream)
        header = next(table, [])
        width = len(header) - 1
        if width < 1 or header[0].strip().lower() != "label":
            raise ValueError(f"{source}: expected label,v,...,v header")
        for detector in detectors:
            order = []
            path = folder / f"{detector}.txt"
            with path.open(encoding="utf-8-sig", newline="") as f:
                for line, record in enumerate(islice(csv.reader(f), k), start=1):
                    x = embedding(record, width, path, line)
                    key = x.tobytes()
                    if key not in indices:
                        indices[key] = len(vectors)
                        vectors.append(x)
                    order.append(indices[key])
            if len(order) < k:
                raise ValueError(f"{path}: requested {k} candidates, found {len(order)}")
            rankings.append(order)

        # Retain only the ranked vectors, even for large dictionary files.
        labels = [-1] * len(vectors)
        rows = [0] * len(vectors)
        for line, record in enumerate(table, start=2):
            if not record or record[0].strip().lower() not in classes:
                raise ValueError(f"{source}:{line}: unknown label")
            key = embedding(record[1:], width, source, line).tobytes()
            if key not in indices:
                continue
            i = indices[key]
            y = classes[record[0].strip().lower()]
            if labels[i] != -1 and labels[i] != y:
                raise ValueError(f"{source}:{line}: conflicting labels for one candidate")
            if rows[i] == 0:
                rows[i], labels[i] = line - 1, y
    if 0 in rows:
        raise ValueError(f"{rows.count(0)} ranked vectors are missing from {source}; "
                         "use identical embeddings and precision in all files")
    return Candidates(np.stack(vectors), labels, rows, rankings)
