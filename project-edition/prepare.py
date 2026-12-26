"""Generate KAEL rankings from a labeled noisy graph and optional external score files."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Detector(nn.Module):
    """TransE distance, or negative plausibility for ComplEx / DistMult."""

    def __init__(self, kind, n_entities, n_relations, dim):
        super().__init__()
        self.kind = kind
        width = dim * (2 if kind == "complex" else 1)
        self.entities = nn.Embedding(n_entities, width, max_norm=1 if kind == "transe" else None)
        self.relations = nn.Embedding(n_relations, width)
        nn.init.xavier_uniform_(self.entities.weight)
        nn.init.xavier_uniform_(self.relations.weight)

    def components(self, batch):
        h, r, t = batch.unbind(1)
        return self.entities(h), self.relations(r), self.entities(t)

    def forward(self, batch):
        h, r, t = self.components(batch)
        if self.kind == "transe":
            return torch.linalg.vector_norm(h + r - t, dim=1)
        if self.kind == "distmult":
            return -(h * r * t).sum(1)
        hr, hi = h.chunk(2, 1)
        rr, ri = r.chunk(2, 1)
        tr, ti = t.chunk(2, 1)
        return -(hr * tr * rr + hi * ti * rr + hr * ti * ri - hi * tr * ri).sum(1)


def read_graph(source):
    graph = {}
    with source.open(encoding="utf-8-sig") as f:
        for line, text in enumerate(f, 1):
            values = text.split()
            if len(values) != 4 or values[-1] not in ("0", "1"):
                raise ValueError(f"{source}:{line}: expected head relation tail 0|1")
            key, label = tuple(values[:3]), int(values[-1])
            if key in graph and graph[key] != label:
                raise ValueError(f"{source}:{line}: conflicting labels for {key}")
            graph[key] = label
    if not graph:
        raise ValueError("the graph is empty")
    return graph


def negatives(batch, known, size, rng):
    """Filter corruptions against all observed facts without inspecting their labels."""
    result = batch.copy()
    for row in result:
        original = tuple(row)
        for _ in range(32):
            row[:] = original
            row[2 if rng.random() < 0.5 else 0] = rng.integers(size)
            if tuple(row) not in known:
                break
        else:
            # Dense neighborhoods may leave only one valid replacement.
            for col in (0, 2):
                row[:] = original
                for replacement in range(size):
                    row[col] = replacement
                    if tuple(row) not in known:
                        break
                else:
                    continue
                break
            else:
                raise ValueError(f"no valid entity corruption for triple IDs {original}")
    return result


def train(kind, xy, known, n_entities, n_relations, options):
    rng = np.random.default_rng(options.seed)
    model = Detector(kind, n_entities, n_relations, options.dim).to(options.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options.lr)
    for _ in range(options.epochs):
        order = rng.permutation(len(xy))
        for start in range(0, len(xy), options.batch_size):
            pos = xy[order[start:start + options.batch_size]]
            neg = negatives(pos, known, n_entities, rng)
            batch = torch.as_tensor(np.concatenate([pos, neg]), device=options.device)
            real, fake = model(batch).chunk(2)
            loss = torch.relu(options.margin + real - fake).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def external_order(path, row_ids, k):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            triple = tuple(row[:3])
            if len(row) != 4 or triple not in row_ids or not np.isfinite(float(row[3])):
                raise ValueError(f"{path}:{line}: expected a known head,relation,tail,score")
            idx = row_ids[triple]
            scores[idx] = max(scores.get(idx, -np.inf), float(row[3]))
    if len(scores) < k:
        raise ValueError(f"{path}: fewer than K distinct triples")
    return sorted(scores, key=scores.get, reverse=True)[:k]


def prepare(options):
    if options.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable, choose --device cpu")
    if min(options.epochs, options.dim, options.batch_size, options.top_k) <= 0:
        raise ValueError("epochs, dim, batch size and top-k must be positive")
    if not 0 < options.lr < np.inf or not 0 < options.margin < np.inf:
        raise ValueError("lr and margin must be positive and finite")
    graph = read_graph(options.raw)
    row_ids = {t: i for i, t in enumerate(graph)}
    k = options.top_k
    if k > len(graph):
        raise ValueError("top-k exceeds the number of unique observed triples")
    kinds = list(dict.fromkeys(["transe", *options.models]))
    orders = {}
    source_paths = [options.raw]
    # Case variants refer to the same ranking file on macOS and Windows.
    names = {name.casefold() for name in kinds}
    for pair in options.scores:
        name, sep, path = pair.partition("=")
        if not sep or not name.isidentifier() or name.casefold() in names:
            raise ValueError("each external ranking requires a unique NAME=FILE argument")
        names.add(name.casefold())
        source_paths.append(Path(path))
        orders[name] = external_order(Path(path), row_ids, k)
    if len(orders) + len(kinds) < 2:
        raise ValueError("at least two detector rankings are needed")
    output = options.output
    files = ["dictionary.csv", "triples.tsv"] + [f"{name}.txt" for name in (*orders, *kinds)]
    for name in files:
        target = output / name
        if target.exists() and any(target.samefile(source) for source in source_paths):
            raise ValueError(f"{target} would overwrite an input file")
    torch.manual_seed(options.seed)
    ent, rel = {}, {}
    xy = np.array([(ent.setdefault(h, len(ent)), rel.setdefault(r, len(rel)),
                    ent.setdefault(t, len(ent))) for h, r, t in graph], dtype=np.int64)
    known = set(map(tuple, xy))
    output.mkdir(exist_ok=True, parents=True)
    for kind in kinds:
        model = train(kind, xy, known, len(ent), len(rel), options)
        with torch.no_grad():
            chunks = torch.as_tensor(xy, device=options.device).split(options.batch_size)
            scores = torch.cat([model(x) for x in chunks]).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite model scores; check the graph or reduce --lr")
            orders[kind] = np.argsort(-scores, kind="stable")[:k]
            if kind == "transe":
                encoder = model
    # Export all arms in the same TransE space, regardless of scoring model.
    with torch.no_grad(), (output / "dictionary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + ["v"] * (3 * options.dim))
        labels = iter(graph.values())
        for chunk in chunks:
            vectors = torch.cat(encoder.components(chunk), dim=1).cpu().tolist()
            for vector in vectors:
                writer.writerow(["anomaly" if next(labels) else "nominal", *vector])
        for kind, order in orders.items():
            batch = torch.as_tensor(xy[order], device=options.device).split(options.batch_size)
            with (output / f"{kind}.txt").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                for chunk in batch:
                    writer.writerows(torch.cat(encoder.components(chunk), dim=1).cpu().tolist())
    with (output / "triples.tsv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f, delimiter="\t").writerows(graph)
    print(f"Prepared {len(graph)} unique triples in {output}")
    print("KAEL options: --detectors", *orders.keys(), "--top-k", k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("prepared"))
    parser.add_argument("--detectors", dest="models", choices=["transe", "complex", "distmult"],
                        nargs="+", default=["transe", "complex"], help="TransE always included")
    parser.add_argument("--scores", action="append", default=[], metavar="NAME=FILE",
                        help="external CSV with head,relation,tail,suspicion score, repeatable")
    parser.add_argument("--top-k", type=int, default=326)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--dim", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    try:
        prepare(args)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
