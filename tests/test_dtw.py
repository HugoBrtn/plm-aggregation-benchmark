#!/usr/bin/env python3
"""DTW of measures/dtw.py on random embeddings (no model needed, CPU or GPU):

1. both similarities against a naive DTW written with Python loops (float64): total score to
   1e-4 relative, path lengths equal;
2. the score per step is the total divided by the path length;
3. on a GPU, embeddings streamed from host memory in small resident chunks give the same
   results as embeddings kept on the GPU (scores to float32 rounding, same paths).

    python tests/test_dtw.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protcomp.measures import dtw as D  # noqa: E402
from protcomp.measures import engine as E  # noqa: E402


def naive(S: np.ndarray) -> tuple[float, int]:
    n, m = S.shape
    dp = np.full((n + 1, m + 1), -np.inf)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = max(dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]) + S[i - 1, j - 1]
    i, j, steps = n, m, 0
    while i > 0 and j > 0:
        steps += 1
        d, u, l = dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
        if d >= u and d >= l:
            i, j = i - 1, j - 1
        elif u >= l:
            i -= 1
        else:
            j -= 1
    return float(dp[n, m]), steps + i + j


def build(device: torch.device, lengths: np.ndarray, raw: list[np.ndarray], force_host: bool) -> E.Embeddings:
    emb = E.Embeddings(lengths, 1, raw[0].shape[1], device, force_host=force_host)
    for i, x in enumerate(raw):
        emb.put(i, torch.from_numpy(x)[None].to(device))
    return emb


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    E.setup_torch(4)
    rng = np.random.default_rng(1)
    lengths = np.array([1, 2, 7, 30, 64, 120, 33])
    dim = 48
    raw = [rng.normal(size=(int(n), dim)).astype(np.float32) * 5 for n in lengths]
    emb = build(device, lengths, raw, force_host=device.type != "cuda")
    stored = [emb.view(i, 1).float().cpu().numpy().astype(np.float64) for i in range(len(lengths))]
    runner = D.runner(emb, device, 2, 1 << 22, 4)
    items = [(q, np.array([t for t in range(len(lengths)) if t != q])) for q in range(len(lengths))]
    results = runner.run_many(items)
    worst = 0.0
    for (q, targets), res in zip(items, results):
        vals = D.values(res)
        for k, t in enumerate(targets):
            x, y = stored[q], stored[t]
            diff = np.sqrt(np.maximum(((x[:, None, :] - y[None, :, :]) ** 2).sum(-1), 1e-8))
            cos = (x / np.linalg.norm(x, axis=1, keepdims=True)) @ (y / np.linalg.norm(y, axis=1, keepdims=True)).T
            for s, (sim, S) in enumerate((("euclid", -diff), ("cosine", cos))):
                score, steps = naive(S)
                worst = max(worst, abs(res[k, s, 0] - score) / max(abs(score), 1e-9))
                assert abs(res[k, s, 0] - score) <= 1e-4 * max(abs(score), 1.0), (sim, q, t, res[k, s, 0], score)
                assert int(res[k, s, 1]) == steps, (sim, q, t, res[k, s, 1], steps)
                assert np.isclose(vals[f"dtw_{sim}_path"][k], res[k, s, 0] / res[k, s, 1])
    runner.close()
    streamed = ""
    if device.type == "cuda":
        host = build(device, lengths, raw, force_host=True)
        r2 = E.Runner(host, device, 2, [D.SIM_FUNCTIONS[s] for s in D.SIMS], 1 << 22, max_batch=4, chunk_rows=150)
        for a, b in zip(results, r2.run_many(items)):
            # Other batch compositions change the float32 accumulation order only.
            assert np.allclose(a[..., 0], b[..., 0], rtol=1e-5, atol=1e-4), np.abs(a - b).max()
            assert np.array_equal(a[..., 1], b[..., 1])
        r2.close()
        streamed = "; streamed chunks equal"
    print(f"[OK] DTW equal to a naive DTW to {worst:.1e} relative, same paths; device {device}{streamed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
