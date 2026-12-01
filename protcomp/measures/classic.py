"""Levels 1 to 3: pooled vectors, K-means centroids and frozen sliced-Wasserstein embedding
(SWE). Per-protein descriptors, then values for any (query, targets) group, so that the same
code serves the SCOPe40 rows (query against every domain) and the explicit pair lists (four
proteomes, single-copy genes).

- Level 1: cosine of the mean, max and first-token ("bos"; first residue for ProtT5)
  poolings, raw and after a PCA to 100 components (randomized solver, random_state 20260720,
  fitted on the pooled vectors of the data set);
- Level 2: K-means K=3 on the residues (MiniBatchKMeans, random_state 20260721 + K, batch
  2048, 30 iterations), centres ordered by weight, optimal one-to-one matching by the best of
  the K! permutations (exact scipy solve for near ties); weighted Euclidean distance, mean
  cosine and weighted cosine of the matched centroids, weights from the cluster proportions;
- Level 3: frozen SWE, residue PCA (64 axes) fitted on 100,000 residues drawn in proportion
  to the lengths (seed 20260722), 16 quantiles per axis; four distances between descriptors.

Speed: the K-means of the proteins are independent, so they run in a process pool
(identical results, one BLAS/OpenMP thread per worker); SWE descriptors on the GPU.

`subset` (indices in the store) restricts every descriptor, and the PCA fits, to these
proteins (SCOPe40 tuning folds); `values` then takes positions in the subset.
"""
from __future__ import annotations

import itertools
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..common import POOLINGS
from ..store import EmbeddingStore

PCA_COMPONENTS = 100
PCA_SEED = 20260720
KMEANS_K = 3
KMEANS_SEED = 20260721
SWE_PCA_SEED = 20260722


# --------------------------------------------------------------------------- cosine

class Cosine:
    family = "cos"

    def __init__(self, store: EmbeddingStore, subset: np.ndarray | None = None):
        from sklearn.decomposition import PCA
        pooled = store.pooled()
        if subset is not None:
            pooled = pooled[subset]
        self.vectors: dict[str, np.ndarray] = {}
        self.valid: dict[str, np.ndarray] = {}
        for p, pool in enumerate(POOLINGS):
            matrix = pooled[:, p, :].astype(np.float32)
            projected = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=PCA_SEED).fit_transform(matrix).astype(np.float32)
            for name, m in ((f"cos_{pool}", matrix), (f"cos_{pool}_pca100", projected)):
                norms = np.linalg.norm(m, axis=1)
                valid = norms > 1e-8
                normed = np.zeros_like(m)
                normed[valid] = m[valid] / norms[valid, None]
                self.vectors[name], self.valid[name] = normed, valid
        self.names = list(self.vectors)
        self.higher = {name: True for name in self.names}

    def values(self, q: int, targets: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for name, v in self.vectors.items():
            sim = (v[targets] @ v[q]).astype(np.float32)
            sim[~self.valid[name][targets]] = np.nan
            if not self.valid[name][q]:
                sim[:] = np.nan
            out[name] = sim
        return out


# --------------------------------------------------------------------------- K-means

KMEANS_NAMES = ("kmeans_euclidean_weighted", "kmeans_cosine_mean", "kmeans_cosine_weighted")
PERMS = np.array(list(itertools.permutations(range(KMEANS_K))), dtype=np.int64)


def ordered_centers_and_weights(matrix: np.ndarray, k: int, random_state: int, batch_size: int = 2048, max_iter: int = 30, n_init: int = 1):
    from sklearn.cluster import MiniBatchKMeans
    n_residues = matrix.shape[0]
    if n_residues >= k:
        km = MiniBatchKMeans(n_clusters=k, random_state=random_state, batch_size=min(max(batch_size, k), n_residues), n_init=n_init, max_iter=max_iter, reassignment_ratio=0.0)
        labels = km.fit_predict(matrix)
        centers = km.cluster_centers_.astype(np.float32, copy=False)
        counts = np.bincount(labels, minlength=k).astype(np.float32)
    else:
        pad = np.repeat(matrix[-1:, :], k - n_residues, axis=0)
        centers = np.concatenate([matrix, pad], axis=0).astype(np.float32, copy=False)
        counts = np.concatenate([np.ones(n_residues, dtype=np.float32), np.zeros(k - n_residues, dtype=np.float32)])
    weights = counts / max(float(counts.sum()), 1.0)
    norms = np.linalg.norm(centers, axis=1)
    order = sorted(range(k), key=lambda idx: (-float(weights[idx]), float(norms[idx]), idx))
    return centers[order].astype(np.float32, copy=False), weights[order].astype(np.float32, copy=False)


_WORKER: dict = {}


def _kmeans_init(dataset_dir: str, rep_key: str) -> None:
    from threadpoolctl import threadpool_limits
    from ..common import parse_rep
    threadpool_limits(1)
    store = EmbeddingStore(dataset_dir, parse_rep(rep_key))
    _WORKER.update(store=store, tokens=store.tokens(), offsets=store.offsets())


def _kmeans_chunk(indices: list[int]):
    store = _WORKER["store"]
    out = []
    for i in indices:
        c, w = ordered_centers_and_weights(store.residues(i, _WORKER["tokens"], _WORKER["offsets"]), KMEANS_K, KMEANS_SEED + KMEANS_K)
        out.append((i, c, w))
    return out


def exact_scores(qc, qw, tc, tw):
    distances = np.linalg.norm(qc[:, None, :] - tc[None, :, :], axis=2)
    q_idx, t_idx = linear_sum_assignment(distances)
    matched = distances[q_idx, t_idx].astype(np.float64)
    alpha = np.sqrt(qw[q_idx].astype(np.float64) * tw[t_idx].astype(np.float64))
    denom = float(alpha.sum())
    weighted = float(np.dot(alpha, matched) / denom) if denom > 1e-12 else np.nan
    q_norm = qc[q_idx] / np.linalg.norm(qc[q_idx], axis=1, keepdims=True).clip(min=1e-12)
    t_norm = tc[t_idx] / np.linalg.norm(tc[t_idx], axis=1, keepdims=True).clip(min=1e-12)
    cosines = np.sum(q_norm * t_norm, axis=1).astype(np.float64)
    return weighted, float(np.mean(cosines)), float(np.dot(alpha, cosines) / denom) if denom > 1e-12 else np.nan


class KMeans:
    family = "kmeans"
    names = list(KMEANS_NAMES)
    higher = {"kmeans_euclidean_weighted": False, "kmeans_cosine_mean": True, "kmeans_cosine_weighted": True}

    def __init__(self, store: EmbeddingStore, workers: int = 1, subset: np.ndarray | None = None):
        ids = np.arange(len(store.offsets()) - 1) if subset is None else np.asarray(subset)
        position = {int(i): k for k, i in enumerate(ids)}
        n = len(ids)
        dim = store.tokens().shape[1]
        centers = np.empty((n, KMEANS_K, dim), dtype=np.float32)
        weights = np.empty((n, KMEANS_K), dtype=np.float32)
        chunks = [[int(i) for i in ids[k:k + 64]] for k in range(0, n, 64)]
        if workers > 1:
            import multiprocessing as mp
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"), initializer=_kmeans_init,
                                     initargs=(str(store.dir.parent.parent), store.rep.key)) as pool:
                for result in pool.map(_kmeans_chunk, chunks):
                    for i, c, w in result:
                        centers[position[i]], weights[position[i]] = c, w
        else:
            _kmeans_init(str(store.dir.parent.parent), store.rep.key)
            for chunk in chunks:
                for i, c, w in _kmeans_chunk(chunk):
                    centers[position[i]], weights[position[i]] = c, w
        self.centers, self.weights = centers, weights
        self.c = centers.astype(np.float64)
        self.w = weights.astype(np.float64)
        self.sq = np.sum(self.c ** 2, axis=-1)
        self.normed = self.c / np.maximum(np.linalg.norm(self.c, axis=-1, keepdims=True), 1e-12)
        self.ambiguous = 0

    def values(self, q: int, targets: np.ndarray) -> dict[str, np.ndarray]:
        q_c = self.c[q]
        qw = self.w[q]
        c, w, sq, normed = self.c[targets], self.w[targets], self.sq[targets], self.normed[targets]
        n = len(targets)
        sqdist = np.sum(q_c ** 2, -1)[None, :, None] + sq[:, None, :] - 2 * np.einsum("kd,njd->nkj", q_c, c)
        distances = np.sqrt(np.clip(sqdist, 0, None))
        idx_k = np.arange(KMEANS_K)
        costs = np.stack([distances[:, idx_k, perm].sum(axis=1) for perm in PERMS])
        best_p = np.argmin(costs, axis=0)
        second = np.partition(costs, 1, axis=0)[1]
        best_cost = costs[best_p, np.arange(n)]
        ambiguous = (second - best_cost) < 1e-6 * np.maximum(np.abs(best_cost), 1.0)
        chosen = PERMS[best_p]
        rows = np.arange(n)[:, None]
        matched = distances[rows, idx_k[None, :], chosen]
        alpha = np.sqrt(qw[None, :] * w[rows, chosen])
        denom = alpha.sum(axis=1)
        ok = denom > 1e-12
        safe = np.where(ok, denom, 1.0)
        weighted = np.where(ok, (alpha * matched).sum(axis=1) / safe, np.nan)
        q_n = q_c / np.maximum(np.linalg.norm(q_c, axis=-1, keepdims=True), 1e-12)
        all_cos = np.einsum("kd,njd->nkj", q_n, normed)
        cosines = all_cos[rows, idx_k[None, :], chosen]
        values = [weighted, cosines.mean(axis=1), np.where(ok, (alpha * cosines).sum(axis=1) / safe, np.nan)]
        for i in np.flatnonzero(ambiguous):
            t = targets[i]
            for k, v in enumerate(exact_scores(self.centers[q], self.weights[q], self.centers[t], self.weights[t])):
                values[k][i] = v
        self.ambiguous += int(ambiguous.sum())
        return {name: v.astype(np.float32) for name, v in zip(KMEANS_NAMES, values)}


# --------------------------------------------------------------------------- SWE

# l2: Euclidean distance of the descriptors (estimate of the sliced Wasserstein distance);
# cosine: cosine of the descriptors centred on their mean over the data set; shape: l2 after
# centring the quantiles of each slice on their mean; white: l2 after dividing each slice by
# the standard deviation of the residues along its axis.
SWE_NAMES = ("swefull_l2_distance", "swefull_cosine", "swefull_shape_l2_distance", "swefull_white_l2_distance")


def fit_residue_pca(store: EmbeddingStore, tokens, offsets, components: int, sample_residues: int, ids: np.ndarray):
    from sklearn.decomposition import PCA
    lengths = np.diff(offsets)
    total = int(lengths[ids].sum())
    target = min(sample_residues, total)
    exact = {int(i): lengths[i] * target / total for i in ids}
    quotas = {i: int(np.floor(v)) for i, v in exact.items()}
    remaining = target - sum(quotas.values())
    for i, _ in sorted(exact.items(), key=lambda item: item[1] - np.floor(item[1]), reverse=True)[:remaining]:
        quotas[i] += 1
    rng = np.random.default_rng(SWE_PCA_SEED)
    rows = []
    for i, quota in quotas.items():
        if quota <= 0:
            continue
        emb = store.residues(i, tokens, offsets)
        rows.append(emb if quota >= lengths[i] else emb[np.sort(rng.choice(lengths[i], size=quota, replace=False))])
    sample = np.concatenate(rows).astype(np.float32, copy=False)
    pca = PCA(n_components=components, svd_solver="randomized", random_state=SWE_PCA_SEED).fit(sample)
    return pca.mean_.astype(np.float32), pca.components_.astype(np.float32)


class SWE:
    family = "swe"
    names = list(SWE_NAMES)
    higher = {"swefull_l2_distance": False, "swefull_cosine": True, "swefull_shape_l2_distance": False, "swefull_white_l2_distance": False}

    def __init__(self, store: EmbeddingStore, device: str = "cpu", slices: int = 64, quantiles: int = 16, sample_residues: int = 100000, subset: np.ndarray | None = None):
        import torch
        from ..common import torch_device
        dev = torch_device(device)
        tokens, offsets = store.tokens(), store.offsets()
        ids = np.arange(len(offsets) - 1) if subset is None else np.asarray(subset)
        n = len(ids)
        mean, dirs = (torch.as_tensor(a, device=dev) for a in fit_residue_pca(store, tokens, offsets, slices, sample_residues, ids))
        levels = (torch.arange(quantiles, device=dev, dtype=torch.float32) + 0.5) / quantiles
        desc = torch.empty((n, slices, quantiles), dtype=torch.float32)
        total = torch.zeros(slices, dtype=torch.float64, device=dev)
        total_sq = torch.zeros_like(total)
        count = 0
        for k, i in enumerate(ids):
            centred = torch.as_tensor(store.residues(int(i), tokens, offsets), device=dev) - mean
            projected = centred @ dirs.T
            desc[k] = torch.quantile(projected, levels, dim=0).T.cpu()
            projected = projected.double()
            total += projected.sum(dim=0)
            total_sq += (projected * projected).sum(dim=0)
            count += projected.shape[0]
        variance = (total_sq - total * total / count) / max(count - 1, 1)
        scale = variance.clamp_min(0).sqrt().float().cpu().clamp_min(1e-8)
        flat = lambda t: t.flatten(1).double().numpy()  # noqa: E731
        self.flat = {
            "swefull_l2_distance": flat(desc),
            "swefull_cosine": flat(desc - desc.mean(dim=0, keepdim=True)),
            "swefull_shape_l2_distance": flat(desc - desc.mean(dim=2, keepdim=True)),
            "swefull_white_l2_distance": flat(desc / scale[None, :, None]),
        }
        self.norms = np.linalg.norm(self.flat["swefull_cosine"], axis=1)
        self.settings = {"slices": slices, "quantiles": quantiles, "pca_sample_residues": sample_residues}

    def values(self, q: int, targets: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for name, f in self.flat.items():
            if name == "swefull_cosine":
                den = self.norms[q] * self.norms[targets]
                sim = (f[targets] @ f[q]) / np.maximum(den, 1e-8)
                sim[den <= 1e-8] = np.nan
                out[name] = sim.astype(np.float32)
            else:
                diff = f[targets] - f[q]
                out[name] = (np.sqrt((diff * diff).sum(axis=1)) / math.sqrt(f.shape[1])).astype(np.float32)
        return out


def build(family: str, store: EmbeddingStore, device: str = "cpu", workers: int = 1, subset: np.ndarray | None = None):
    if family == "cos":
        return Cosine(store, subset)
    if family == "kmeans":
        return KMeans(store, workers=workers, subset=subset)
    if family == "swe":
        return SWE(store, device=device, subset=subset)
    raise SystemExit(f"[ERROR] unknown measure family {family!r} (cos, kmeans, swe)")


def default_workers() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
