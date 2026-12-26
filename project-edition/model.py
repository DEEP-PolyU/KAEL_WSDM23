"""Three-stage KAEL ensemble. Equations and algorithm numbers refer to Dong et al. (2023)."""

from dataclasses import dataclass
from math import isfinite
from typing import Callable

import torch


@dataclass(frozen=True)
class Decision:
    candidate: int
    phase: str
    detector: int | None
    score: float | None
    feedback: int | None


def choose_ridge(x, y):
    """Select a penalty by CV on observations already queried, never on future labels."""
    if len(y) < 10:
        return 1.0
    grid = torch.linspace(0.001, 1, 100, dtype=x.dtype, device=x.device)
    error = torch.zeros_like(grid)
    folds = torch.arange(len(y), device=x.device) % 10
    for fold in range(10):
        holdout = folds == fold
        # Ridge solutions for the entire penalty grid share one SVD per fold.
        u, s, vh = torch.linalg.svd(x[~holdout], full_matrices=False)
        scaled = (s * (u.T @ y[~holdout]))[:, None] / (s.square()[:, None] + grid)
        predicted = (x[holdout] @ vh.T) @ scaled
        error += (predicted - y[holdout, None]).square().sum(0)
    return grid[error.argmin()].item()


class Arm:
    """Independent ridge predictor and confidence bound for one base detector."""

    def __init__(self, features, order, initial, feedback, penalty, alpha):
        self.features = features
        self.order = torch.as_tensor(order, dtype=torch.long, device=features.device)
        self.x = features[self.order]
        self.alpha = alpha
        self.penalty = penalty
        self.history = list(initial)
        self.rewards = list(feedback)
        self.fit()

    def fit(self):
        # A = X'X + lambda I. Solve Eq. 7; cache the diagonal needed by Eq. 10.
        x = self.features[self.history]
        y = self.features.new_tensor(self.rewards)
        self.ridge = self.penalty if self.penalty is not None else choose_ridge(x, y)
        gram = x.T @ x
        gram.diagonal().add_(self.ridge)
        self.inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram))
        self.beta = self.inverse @ (x.T @ y)
        self.variance = ((self.x @ self.inverse) * self.x).sum(1)

    def update(self, candidate, reward):
        # Sherman-Morrison update, algebraically equivalent to refitting Eq. 7.
        x = self.features[candidate]
        v = self.inverse @ x
        scale = 1 + x @ v
        self.beta += v * ((reward - x @ self.beta) / scale)
        self.inverse -= torch.outer(v, v) / scale
        self.variance -= (self.x @ v).square() / scale
        self.history.append(candidate)
        self.rewards.append(reward)

    def scores(self):
        return self.x @ self.beta + self.alpha * self.variance.clamp_min(0).sqrt()


@torch.no_grad()
def select(features: torch.Tensor, rankings: list[list[int]], oracle: Callable[[int], int],
           k: int, budget: int, ridge: float | None = None, alpha: float = 100.0,
           pair_fallback: bool = False):
    """Return (selected, queries, per-arm penalties). Oracle is called once per query.

    features uses compact, zero-based candidate IDs. rankings are lists of IDs,
    one list per detector ordered most suspicious first. None selects ridge by CV.
    """
    if features.ndim != 2 or not torch.isfinite(features).all() or features.shape[1] == 0:
        raise ValueError("features must be a finite matrix with at least one column")
    if k < 1 or not 0 <= budget <= k or len(rankings) < 2:
        raise ValueError("require k > 0, 0 <= budget <= k and at least two detectors")
    if ridge is not None and (not isfinite(ridge) or ridge <= 0):
        raise ValueError("ridge must be positive and finite")
    if not isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be non-negative and finite")
    features = features.to(dtype=torch.float64)
    orders = [list(dict.fromkeys(r[:k])) for r in rankings]
    if not all(orders):
        raise ValueError("every detector must supply at least one candidate")
    pool = set().union(*orders)
    if min(pool) < 0 or max(pool) >= len(features) or len(pool) < k:
        raise ValueError("need at least k distinct candidates with valid feature IDs")

    def query(candidate):
        value = oracle(candidate)
        if value not in (0, 1):
            raise ValueError("oracle must return 0 (normal) or 1 (error)")
        return int(value)

    # §3.3.1: one query per shared triple. Preserve first-detector order under a cap.
    shared = set.intersection(*map(set, orders))
    if not shared and pair_fallback:
        shared = set(orders[0]).intersection(orders[1])
    initial = [i for i in orders[0] if i in shared][:budget]
    rewards = [query(i) for i in initial]
    queries = [Decision(i, "initialization", None, None, y)
               for i, y in zip(initial, rewards)]
    selected = queries.copy()  # Algorithm 2 fills K - Q1 - c2 slots.
    arms = [Arm(features, order, initial, rewards, ridge, alpha) for order in orders]
    used = torch.zeros(len(features), dtype=torch.bool, device=features.device)
    used[initial] = True
    scores = [arm.scores() for arm in arms]

    # Algorithm 1: take the highest upper confidence bound across all arms.
    # Mask queried IDs globally, update only the arm that made the proposal.
    for _ in range(budget - len(initial)):
        peaks = [s.masked_fill(used[arm.order], -torch.inf).max(dim=0)
                 for s, arm in zip(scores, arms)]
        j = torch.stack([p.values for p in peaks]).argmax().item()
        peak = peaks[j]
        arm = arms[j]
        i = arm.order[peak.indices].item()
        reward = query(i)
        used[i] = True
        event = Decision(i, "training", j, peak.values.item(), reward)
        queries.append(event)
        if reward:
            selected.append(event)
        arm.update(i, reward)
        scores[j] = arm.scores()

    # Algorithm 2: each arm is now frozen; a global sort with deduplication
    # gives the same order as repeatedly taking the best remaining proposal.
    if ridge is None:
        for arm in arms:
            if len(arm.history) > len(initial) and len(arm.history) >= 10:
                arm.fit()
    remaining = k - len(selected)
    if remaining:
        seen = {e.candidate for e in queries}
        proposals = [(score, j, i) for j, arm in enumerate(arms)
                     for score, i in zip(arm.scores().tolist(), orders[j]) if i not in seen]
        for score, j, i in sorted(proposals, key=lambda p: -p[0]):
            if i in seen:
                continue
            seen.add(i)
            selected.append(Decision(i, "application", j, score, None))
            if len(selected) == k:
                break
        if len(selected) != k:
            raise ValueError("too few distinct unqueried candidates to fill K after queries; "
                             "reduce the budget or provide more diverse detector rankings")
    return selected, queries, [arm.ridge for arm in arms]
