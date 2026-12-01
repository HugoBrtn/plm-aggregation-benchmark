"""SCOPe40 ground truth, evaluation and compact storage of the scores.

Evaluation of the Foldseek benchmark (github.com/steineggerlab/foldseek-analysis,
scopbenchmark: bench.noselfhit.awk and bench.fdr.noselfhit.awk), reimplemented:
- sensitivity up to the first false positive (target of another fold), counted at three
  exclusive levels (family; superfamily outside the family; fold outside the
  superfamily) with the denominators of the awk script; mean over the queries;
- precision-recall over all (query, target) pairs ranked together, awk weights.

Views: `ScopeView` restricts the domains to a set of whole folds (tuning or held-out half
of splits.json). Since folds are kept whole, the family, superfamily and
fold counts, hence the denominators, are those of the full set; only the false positives
are fewer.

Compact scores: per measure, one .npz with, per query, the sensitivities on the
full row, the K = 2,000 best targets and their scores (precision-recall), and the
Spearman correlation between the score and the target length.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

LEVELS = ("fam", "sfam", "fold")
TOP_K = 2000
NO_TARGET = np.iinfo(np.uint16).max
TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz


class Truth:
    """Labels of a set of domains (local indices 0..n-1) and the queries evaluated."""

    def __init__(self, domains: pd.DataFrame, queries: np.ndarray | None = None):
        domains = domains.reset_index(drop=True)
        self.index = {d: i for i, d in enumerate(domains["id"])}
        if "file_name" in domains:
            self.index.update({f: i for i, f in enumerate(domains["file_name"])})
        codes = {}
        for level, col in (("fam", "family"), ("sfam", "superfamily"), ("fold", "fold")):
            _, codes[level] = np.unique(domains[col].to_numpy(), return_inverse=True)
            setattr(self, f"{level}_cnt", np.bincount(codes[level])[codes[level]])
        self.fam, self.sfam, self.fold = codes["fam"], codes["sfam"], codes["fold"]
        self.queries = np.flatnonzero(domains["is_query"].to_numpy()) if queries is None else np.asarray(queries, dtype=np.int64)
        self.length = domains["length"].to_numpy(np.float64)
        self.den = np.stack([self.fam_cnt - 1, self.sfam_cnt - (self.fam_cnt - 1), self.fold_cnt - (self.sfam_cnt - 1)], axis=1).astype(np.float64)
        fam, sfam, fold = self.fam_cnt - 1, self.sfam_cnt - 1, self.fold_cnt - 1
        self.tp_w = np.stack([1 / np.maximum(fam, 1), 1 / np.maximum(sfam - fam, 1), 1 / np.maximum(fold - sfam, 1)], axis=1)
        fp_norm = np.maximum(fold - sfam, fam)
        self.fp_w = 1 / np.where(fp_norm == 0, 1, fp_norm)
        self.length_rank = rankdata(self.length)

    def labels(self, q: int, targets: np.ndarray) -> np.ndarray:
        """0 = false positive (other fold), 1 = family, 2 = superfamily, 3 = fold."""
        out = np.zeros(len(targets), dtype=np.int8)
        out[self.fold[targets] == self.fold[q]] = 3
        out[self.sfam[targets] == self.sfam[q]] = 2
        out[self.fam[targets] == self.fam[q]] = 1
        return out


class ScopeView:
    """Domains of whole folds (all, tuning half or held-out half) and their queries.

    `ids` are the indices in the full protein table (rows of the embedding store);
    the truth uses local indices 0..len(ids)-1."""

    def __init__(self, domains: pd.DataFrame, splits: dict | None, part: str = "all", n_queries: int = 0, seed: int = 0):
        tuning = set(splits["tuning_folds"]) if splits else set()
        if part == "all":
            mask = np.ones(len(domains), dtype=bool)
        elif part in ("tuning", "heldout"):
            in_tuning = domains["fold"].isin(tuning).to_numpy()
            mask = in_tuning if part == "tuning" else ~in_tuning
        else:
            raise SystemExit(f"[ERROR] unknown SCOPe40 part {part!r} (all, tuning, heldout)")
        self.part = part
        self.ids = np.flatnonzero(mask)
        local = domains.iloc[self.ids].reset_index(drop=True)
        queries = np.flatnonzero(local["is_query"].to_numpy())
        if n_queries and n_queries < len(queries):
            queries = np.sort(np.random.default_rng(seed).choice(queries, size=n_queries, replace=False))
        self.domains = local
        self.truth = Truth(local, queries)


def first_fp_sensitivity(truth: Truth, q: int, ranked: np.ndarray) -> np.ndarray:
    ranked = ranked[ranked != q]
    labels = truth.labels(q, ranked)
    fp = np.flatnonzero(labels == 0)
    before = labels[: fp[0]] if len(fp) else labels
    found = np.array([(before == 1).sum(), (before == 2).sum(), (before == 3).sum()], dtype=np.float64)
    return found / truth.den[q]


def rank_row(row: np.ndarray, higher_is_similar: bool) -> np.ndarray:
    """Indices of the finite entries of a row, best first (stable sort, float32 values)."""
    row = np.asarray(row, dtype=np.float32).astype(np.float64)
    valid = np.flatnonzero(np.isfinite(row))
    key = -row[valid] if higher_is_similar else row[valid]
    return valid[np.argsort(key, kind="stable")]


def row_sensitivity(truth: Truth, q: int, row: np.ndarray, higher_is_similar: bool = True) -> np.ndarray:
    return first_fp_sensitivity(truth, q, rank_row(row, higher_is_similar))


def length_spearman(truth: Truth, q: int, row: np.ndarray, higher_is_similar: bool) -> float:
    row = np.asarray(row, dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(row))
    valid = valid[valid != q]
    if len(valid) < 3:
        return np.nan
    score = row[valid] if higher_is_similar else -row[valid]
    a, b = rankdata(score), truth.length_rank[valid]
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def pr_curve(truth: Truth, q_idx: np.ndarray, t_idx: np.ndarray, scores: np.ndarray, higher_is_similar: bool, points: int = 0) -> dict:
    keep = (q_idx != t_idx) & np.isfinite(scores)
    q_idx, t_idx, scores = q_idx[keep], t_idx[keep], scores[keep]
    order = np.argsort(-scores if higher_is_similar else scores, kind="stable")
    q_idx, t_idx = q_idx[order], t_idx[order]
    same_fold = truth.fold[q_idx] == truth.fold[t_idx]
    same_sfam = truth.sfam[q_idx] == truth.sfam[t_idx]
    same_fam = truth.fam[q_idx] == truth.fam[t_idx]
    fp = np.cumsum(np.where(~same_fold, truth.fp_w[q_idx], 0.0))
    out = {}
    for k, (level, mask) in enumerate((("fam", same_fam), ("sfam", same_sfam & ~same_fam), ("fold", same_fold & ~same_sfam))):
        tp = np.cumsum(np.where(mask, truth.tp_w[q_idx, k], 0.0))
        precision = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
        recall = tp / len(truth.queries)
        out[f"pr_auc_{level}"] = float(TRAPEZOID(np.concatenate([[precision[0]], precision]), np.concatenate([[0.0], recall]))) if len(recall) else 0.0
        out[f"max_recall_{level}"] = float(recall[-1]) if len(recall) else 0.0
        if points > 0 and len(recall):
            grid = np.linspace(0.0, recall[-1], points)
            at = np.minimum(np.searchsorted(recall, grid, side="left"), len(recall) - 1)
            out[f"curve_{level}"] = np.column_stack([grid, precision[at]])
    return out


class ScoreStore:
    """Compact scores of one measure: top_idx uint16 (Q, K), top_score float32 (Q, K),
    sens float32 (Q, 3), len_rho float32 (Q,), done bool (Q,). Rows follow truth.queries."""

    def __init__(self, truth: Truth, higher_is_similar: bool, k: int = TOP_K, arrays: dict | None = None):
        self.truth, self.higher, self.k = truth, higher_is_similar, k
        self.a = arrays if arrays is not None else self.empty(len(truth.queries), k)

    @staticmethod
    def empty(n_q: int, k: int) -> dict:
        return {"top_idx": np.full((n_q, k), NO_TARGET, np.uint16), "top_score": np.full((n_q, k), np.nan, np.float32),
                "sens": np.zeros((n_q, 3), np.float32), "len_rho": np.full(n_q, np.nan, np.float32), "done": np.zeros(n_q, bool)}

    def put(self, r: int, row: np.ndarray) -> None:
        q = int(self.truth.queries[r])
        row = np.asarray(row, dtype=np.float32)
        ranked = rank_row(row, self.higher)
        ranked = ranked[ranked != q]
        self.a["sens"][r] = first_fp_sensitivity(self.truth, q, ranked)
        top = ranked[: self.k]
        self.a["top_idx"][r] = NO_TARGET
        self.a["top_score"][r] = np.nan
        self.a["top_idx"][r, : len(top)] = top
        self.a["top_score"][r, : len(top)] = row[top]
        self.a["len_rho"][r] = length_spearman(self.truth, q, row, self.higher)
        self.a["done"][r] = True

    @classmethod
    def open_rows(cls, truth: Truth, higher_is_similar: bool, work: Path, name: str, k: int = TOP_K) -> "ScoreStore":
        """Resumable variant: memory-mapped arrays in <work>/<name>.<array>.npy."""
        work.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for key, init in cls.empty(1, k).items():
            path = work / f"{name}.{key}.npy"
            shape = (len(truth.queries),) + init.shape[1:]
            if path.exists():
                arrays[key] = np.load(path, mmap_mode="r+")
                if arrays[key].shape != shape:
                    raise SystemExit(f"[ERROR] {path} has shape {arrays[key].shape}, expected {shape}")
            else:
                arrays[key] = np.lib.format.open_memmap(path, mode="w+", dtype=init.dtype, shape=shape)
                arrays[key][:] = init[0]
        return cls(truth, higher_is_similar, k, arrays)

    def flush(self) -> None:
        for array in self.a.values():
            if isinstance(array, np.memmap):
                array.flush()

    def save(self, path: Path, extra: dict | None = None) -> None:
        if not np.all(self.a["done"]):
            raise SystemExit(f"[ERROR] {path.stem}: {int((~np.asarray(self.a['done'])).sum())} rows missing, not saved")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, higher_is_similar=np.array(self.higher), **{k: np.asarray(v) for k, v in self.a.items() if k != "done"}, **(extra or {}))
        os.replace(tmp, path)


def save_matrix_scores(path: Path, truth: Truth, matrix: np.ndarray, higher_is_similar: bool) -> np.ndarray:
    """Stores a complete (queries x domains) matrix in compact form; returns the sensitivities."""
    store = ScoreStore(truth, higher_is_similar)
    for r in range(len(truth.queries)):
        store.put(r, matrix[r])
    store.save(path)
    return store.a["sens"]


def load_scores(path: Path) -> dict:
    with np.load(path) as f:
        return {key: f[key] for key in f.files}


def evaluate_scores(truth: Truth, scores: dict, points: int = 0) -> tuple[np.ndarray, dict]:
    top = scores["top_idx"].astype(np.int64)
    keep = scores["top_idx"] != NO_TARGET
    q_idx = np.broadcast_to(truth.queries[:, None], top.shape)[keep]
    return scores["sens"].astype(np.float64), pr_curve(truth, q_idx, top[keep], scores["top_score"][keep].astype(np.float64), bool(scores["higher_is_similar"]), points)
