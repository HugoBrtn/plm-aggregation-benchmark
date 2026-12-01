"""Level 4, order-aware comparison: dynamic time warping (DTW) on the residue embeddings of
one layer.

Two residue similarities, aligned by the same global DTW (measures/engine.py: steps (1,0),
(0,1), (1,1), no gap cost):

- euclid: S_ij = -||x_i - y_j||;
- cosine: S_ij = cos(x_i, y_j), independent of the norm of the embeddings.

Outputs per pair and similarity: total DTW score and score per step of the path (total
divided by the number of aligned pairs), measures dtw_<sim>_total and dtw_<sim>_path. The
embeddings are the stored ones of the other levels (store.py).
"""
from __future__ import annotations

import numpy as np
import torch

from . import engine as E

SIMS = ("euclid", "cosine")


def euclid(b: E.Batch) -> torch.Tensor:
    return E.neg_distance(b)


def cosine(b: E.Batch) -> torch.Tensor:
    """x.y / (max(|x|, 1e-12) max(|y|, 1e-12)), from the products and squared norms shared
    with euclid (one matrix product per batch for both similarities)."""
    norm_t = b.sq_flat.sqrt().clamp_min(1e-12)
    norm_q = b.sq_query.sqrt().clamp_min(1e-12)
    return b.scatter(b.dot() / (norm_t[:, None] * norm_q[None, :]))


SIM_FUNCTIONS = {"euclid": euclid, "cosine": cosine}


def measure_names(sims=SIMS) -> list[str]:
    return [f"dtw_{s}_{o}" for s in sims for o in ("total", "path")]


def load(store, device: torch.device, subset: np.ndarray | None = None) -> E.Embeddings:
    """Residues of a stored representation (normalised if the representation asks for it),
    on the GPU if they fit."""
    views, lengths = store.device_cache(device, subset)
    emb = E.Embeddings(lengths, 1, views[0].shape[1] if views else 0, device)
    for i, v in enumerate(views):
        emb.put(i, v[None])
    del views
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return emb


def runner(emb: E.Embeddings, device: torch.device, threads: int, budget: int, max_batch: int, sims=SIMS) -> E.Runner:
    return E.Runner(emb, device, threads, [SIM_FUNCTIONS[s] for s in sims], budget, max_batch=max_batch)


def values(res: np.ndarray, sims=SIMS) -> dict[str, np.ndarray]:
    """res (T, len(sims), 2) of Runner.run_all -> {measure name: values}."""
    out = {}
    for k, s in enumerate(sims):
        out[f"dtw_{s}_total"] = res[:, k, 0]
        out[f"dtw_{s}_path"] = res[:, k, 0] / res[:, k, 1]
    return out
