"""GPU / CPU engine of the order-aware level: residue similarity matrices on the GPU, global
DTW on the CPU (numba).

Residues of every protein are kept in memory (float16, on the GPU if they fit, otherwise in
pinned host memory), sorted by length, one row per residue. For one query against a list of
targets, the targets are grouped in GPU batches of neighbouring lengths; the products between
the query and the targets are computed once per batch and shared by the similarities
(measures/dtw.py), the similarity matrices are copied to the host on a second CUDA stream, and
the DTW runs in a thread pool, one numba call per group of pairs (no Python per pair).

DTW: steps (1,0), (0,1), (1,1), no gap cost; the path starts at (1,1) and ends at (n,m); ties
are broken towards the diagonal, then the vertical step (same convention as the DTW of ARIES,
github.com/Singh-Lab/ARIES, pairwise.DTW). Outputs per pair: total score and path length.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

try:
    from numba import njit
    NUMBA_ERROR = None
except Exception as exc:  # pragma: no cover
    njit = None
    NUMBA_ERROR = exc

EPSILON = 1e-8


def gpu_reserve(device: torch.device, reserve_gb: float) -> float:
    """Bytes of GPU memory left free for the working set: reserve_gb, at most a quarter of
    the memory of the device (small GPUs)."""
    total = torch.cuda.get_device_properties(device).total_memory
    return min(reserve_gb * 2 ** 30, 0.25 * total)


# --------------------------------------------------------------------------- embeddings

class Embeddings:
    """Residues of every protein, float16, residue-major: one row per residue holding its
    `keep` stacked states (always 1 here). Proteins are stored by increasing length, so that
    the targets of a GPU batch are one contiguous block of rows."""

    def __init__(self, lengths: np.ndarray, keep: int, dim: int, device: torch.device, reserve_gb: float = 8.0, force_host: bool = False):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.keep, self.dim = keep, dim
        self.width = keep * dim
        self.order = np.argsort(self.lengths, kind="stable")
        starts = np.zeros(len(self.lengths), dtype=np.int64)
        starts[self.order] = np.concatenate([[0], np.cumsum(self.lengths[self.order])[:-1]])
        self.starts = starts
        total = int(self.lengths.sum())
        need = total * self.width * 2
        self.on_gpu = False
        if device.type == "cuda" and not force_host:
            free, _ = torch.cuda.mem_get_info(device)
            self.on_gpu = need < free - gpu_reserve(device, reserve_gb)
        if self.on_gpu:
            self.data = torch.empty((total, self.width), dtype=torch.float16, device=device)
        else:
            try:
                self.data = torch.empty((total, self.width), dtype=torch.float16, pin_memory=device.type == "cuda")
            except RuntimeError:
                self.data = torch.empty((total, self.width), dtype=torch.float16)
        where = "on the GPU" if self.on_gpu else ("in host memory (targets streamed to the GPU in resident chunks)" if device.type == "cuda" else "in host memory")
        print(f"[INFO] DTW: {total} residues x {dim} = {need / 2 ** 30:.1f} GB kept {where}", flush=True)

    def put(self, i: int, states: torch.Tensor) -> None:
        """states: (keep, L_i, d)."""
        s, n = int(self.starts[i]), int(self.lengths[i])
        self.data[s:s + n].copy_(states.to(torch.float16).permute(1, 0, 2).reshape(n, self.width))

    def view(self, i: int, states: int) -> torch.Tensor:
        s = int(self.starts[i])
        return self.data[s:s + int(self.lengths[i]), (self.keep - states) * self.dim:]


# --------------------------------------------------------------------------- similarity (GPU)

class Batch:
    """One query against the targets of one GPU batch. The targets are kept flat, (R, w)
    float32 residues with their squared norms; the products with the query are computed once
    (`dot`, shared by every similarity of the batch) and laid out by `scatter` in the padded
    (B, n, M) form of the similarity, padding columns at 0."""

    def __init__(self, query: torch.Tensor, sq_query: torch.Tensor, flat: torch.Tensor, sq_flat: torch.Tensor, dest: torch.Tensor,
                 lengths: torch.Tensor, n_targets: int, width: int):
        self.query, self.sq_query, self.flat, self.sq_flat = query, sq_query, flat, sq_flat
        self.dest, self.lengths, self.B, self.M = dest, lengths, n_targets, width
        self._dot = None

    @property
    def n(self) -> int:
        return self.query.shape[0]

    def dot(self) -> torch.Tensor:
        """x_j . y_i, (R, n)."""
        if self._dot is None:
            self._dot = torch.matmul(self.flat, self.query.T)
        return self._dot

    def valid(self) -> torch.Tensor:
        return torch.arange(self.M, device=self.query.device)[None, :] < self.lengths[:, None]  # (B, M)

    def scatter(self, x: torch.Tensor) -> torch.Tensor:
        """(R, n) -> (B, n, M), 0 on the padding columns."""
        out = x.new_zeros((self.B * self.M, x.shape[1]))
        out.index_copy_(0, self.dest, x)
        return out.view(self.B, self.M, -1).transpose(1, 2)


def neg_distance(b: Batch) -> torch.Tensor:
    """-||x_i - y_j|| (B, n, M), padding columns at 0: |x|^2 + |y|^2 - 2 x.y, clamped at
    1e-8 before the square root."""
    dist = b.dot().mul(-2.0).add(b.sq_flat[:, None] + b.sq_query[None, :]).clamp_min(EPSILON).sqrt()
    return b.scatter(dist.neg_())


# --------------------------------------------------------------------------- DTW (CPU)

if njit is not None:
    @njit(cache=True, nogil=True)
    def dtw_group(S, m, slots, out, k):
        """Global DTW of S[g, :, :m[g]] for every g (steps (1,0), (0,1), (1,1), no gap cost,
        ties broken towards the diagonal, then the vertical step): out[slots[g], k] = (total
        score, path length). One reused float32 table; only its borders are initialised (every
        inner cell is written before it is read)."""
        G, n, M = S.shape
        dp = np.empty((n + 1) * (M + 1), dtype=np.float32)
        ninf = np.float32(-np.inf)
        for g in range(G):
            mg = m[g]
            w = mg + 1
            for j in range(w):
                dp[j] = ninf
            dp[0] = np.float32(0.0)
            for i in range(1, n + 1):
                row = i * w
                prev = row - w
                dp[row] = ninf
                # max() without branches: the value of a cell does not depend on which
                # predecessor wins a tie; the backtrack below breaks the ties.
                left = dp[row]
                for j in range(1, w):
                    left = max(max(dp[prev + j - 1], dp[prev + j]), left) + S[g, i - 1, j - 1]
                    dp[row + j] = left
            i, j = n, mg
            path_len = 0
            while i > 0 and j > 0:
                path_len += 1
                diag = dp[(i - 1) * w + j - 1]
                up = dp[(i - 1) * w + j]
                left = dp[i * w + j - 1]
                if diag >= up and diag >= left:
                    i -= 1
                    j -= 1
                elif up >= left:
                    i -= 1
                else:
                    j -= 1
            path_len += i + j  # remaining steps along a border
            out[slots[g], k, 0] = dp[n * w + mg]
            out[slots[g], k, 1] = path_len

    def dtw(S: np.ndarray) -> tuple[float, int]:
        """Total score and path length of one similarity matrix (n, m)."""
        out = np.zeros((1, 1, 2))
        dtw_group(np.ascontiguousarray(S, dtype=np.float32)[None], np.array([S.shape[1]], dtype=np.int64), np.zeros(1, dtype=np.int64), out, 0)
        return float(out[0, 0, 0]), int(out[0, 0, 1])
else:  # pragma: no cover
    dtw_group = dtw = None


def _align_group(S: np.ndarray, m: np.ndarray, slots: np.ndarray, out: np.ndarray, k: int, event=None) -> None:
    if event is not None:
        event.synchronize()
    dtw_group(S, m, slots, out, k)


def setup_torch(threads: int) -> None:
    torch.set_num_threads(max(1, threads))
    # TF32 would round the distances to 10 bits of mantissa; the DTW ties depend on float32 values.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Source:
    """Rows the GPU batches read: `data` (rows, keep * d) float16 on the compute device,
    `start` row of each protein in it (-1 if absent), `sq` squared norms of the features
    used, float32."""

    def __init__(self, data: torch.Tensor, start: np.ndarray, sq: torch.Tensor):
        self.data, self.start, self.sq = data, start, sq


class Runner:
    """Queries against lists of targets: GPU batches of neighbouring target lengths under two
    budgets (B x n x M similarity cells, R x w float32 target values), similarity matrices
    copied to pinned host memory on a second CUDA stream, numba DTW in a thread pool (one
    call per group of pairs), a few batches in flight.

    Embeddings on the GPU: every batch reads them in place. Embeddings in host memory (too
    large for the GPU): `run_many` loads the targets of all its queries into a resident GPU
    buffer, chunk after chunk, and runs every query against each chunk, so that each residue
    crosses the PCIe bus once per call instead of once per query.

    `sims`: functions (Batch) -> S (B, n, M), each aligned by the same DTW. `chunk_rows`
    caps the resident buffer (tests)."""

    def __init__(self, emb: Embeddings, device: torch.device, threads: int, sims: list, budget: int = 1 << 25, feature_bytes: int = 2 << 30,
                 max_batch: int = 512, states: int = 1, reserve_gb: float = 6.0, depth: int = 4, chunk_rows: int | None = None):
        if dtw_group is None:
            raise SystemExit(f"[ERROR] numba is required for DTW (import failed: {NUMBA_ERROR!r})")
        self.states = int(states)
        if self.states > emb.keep:
            raise ValueError(f"{self.states} states asked, {emb.keep} kept")
        self.emb, self.device = emb, device
        self.sims = sims
        self.threads = max(1, threads)
        self.executor = ThreadPoolExecutor(max_workers=self.threads)
        self.budget, self.max_batch = budget, max_batch
        self.col = (emb.keep - self.states) * emb.dim
        self.width = self.states * emb.dim
        self.max_rows = max(1, feature_bytes // (4 * self.width))
        self.reserve = gpu_reserve(device, reserve_gb) if device.type == "cuda" else 0.0
        self.depth = depth
        self.chunk_rows = chunk_rows
        self.cuda = device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device) if self.cuda else None
        self.in_flight: deque = deque()
        self.buffer, self.buffer_capped = None, False
        self.full = None
        if emb.data.device.type == device.type and chunk_rows is None:
            self.full = Source(emb.data, emb.starts, self._norms(emb.data))
        # Compile (or load from the numba cache) before the worker threads call it.
        dtw_group(np.zeros((1, 1, 1), dtype=np.float32), np.ones(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros((1, 1, 2)), 0)

    def close(self) -> None:
        self._drain()
        self.executor.shutdown(wait=True)
        self.buffer = self.full = None
        if self.cuda:
            torch.cuda.empty_cache()

    # ----------------------------------------------------------------- helpers

    def _norms(self, data: torch.Tensor) -> torch.Tensor:
        out = torch.empty(data.shape[0], dtype=torch.float32, device=data.device)
        step = max(1, (256 << 20) // (4 * self.width))
        for a in range(0, data.shape[0], step):
            x = data[a:a + step, self.col:].float()
            out[a:a + step] = (x * x).sum(-1)
        return out

    def _dev(self, a: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))
        return t.pin_memory().to(self.device, non_blocking=True) if self.cuda else t

    def batches(self, lengths_sorted: np.ndarray, n: int) -> list[slice]:
        out, start = [], 0
        while start < len(lengths_sorted):
            stop = start + 1
            while (stop < len(lengths_sorted) and stop - start < self.max_batch and (stop - start + 1) * n * lengths_sorted[stop] <= self.budget
                   and (stop - start + 1) * lengths_sorted[stop] <= self.max_rows):
                stop += 1
            out.append(slice(start, stop))
            start = stop
        return out

    def _ensure_buffer(self, need_rows: int) -> int:
        """Resident buffer of at least min(need_rows, what fits) rows; returns its size."""
        if self.buffer is not None and (self.buffer.shape[0] >= need_rows or self.buffer_capped):
            return self.buffer.shape[0]
        self.buffer = None
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(self.device)
        # Working set of one batch next to the buffer: float32 targets (up to max_rows x width),
        # their float16 gather, the live (B, n, M) float32 matrices and those in flight to the host.
        work = 6 * self.max_rows * self.width + (12 + self.depth * len(self.sims)) * 4 * self.budget
        cap = int((free - self.reserve - work) // (2 * self.emb.width))
        if self.chunk_rows is not None:
            cap = min(cap, self.chunk_rows)
        longest = int(self.emb.lengths.max())
        if cap < longest:
            raise RuntimeError(f"no GPU memory left for a resident chunk ({cap} rows, longest protein {longest})")
        rows = min(cap, max(need_rows, 1 << 13))
        self.buffer_capped = rows < need_rows
        self.buffer = torch.empty((rows, self.emb.width), dtype=torch.float16, device=self.device)
        return rows

    def _load(self, proteins: np.ndarray) -> Source:
        """proteins sorted by storage row; copies them into the buffer, one copy per
        contiguous run of rows."""
        emb = self.emb
        starts, lengths = emb.starts[proteins], emb.lengths[proteins]
        local = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        breaks = np.flatnonzero(starts[1:] != starts[:-1] + lengths[:-1]) + 1
        for a, b in zip(np.concatenate([[0], breaks]), np.concatenate([breaks, [len(proteins)]])):
            s, e = int(starts[a]), int(starts[b - 1] + lengths[b - 1])
            self.buffer[int(local[a]):int(local[a]) + e - s].copy_(emb.data[s:e], non_blocking=True)
        start = np.full(len(emb.lengths), -1, dtype=np.int64)
        start[proteins] = local
        rows = int(lengths.sum())
        return Source(self.buffer[:rows], start, self._norms(self.buffer[:rows]))

    def _batch(self, src: Source, query: torch.Tensor, sq_query: torch.Tensor, st: np.ndarray, lens: np.ndarray) -> Batch:
        n_t, width, total = len(lens), int(lens.max()), int(lens.sum())
        offs = np.cumsum(lens) - lens
        ar = np.arange(total, dtype=np.int64)
        if n_t == 1 or np.all(st[1:] == st[:-1] + lens[:-1]):
            lo = int(st[0])
            flat, sq = src.data[lo:lo + total, self.col:], src.sq[lo:lo + total]
        else:
            idx = self._dev(np.repeat(st - offs, lens) + ar)
            flat, sq = src.data[:, self.col:].index_select(0, idx), src.sq.index_select(0, idx)
        dest = self._dev(np.repeat(np.arange(n_t, dtype=np.int64) * width - offs, lens) + ar)
        return Batch(query, sq_query, flat.float(), sq, dest, self._dev(lens), n_t, width)

    def _dispatch(self, S: torch.Tensor, k: int, lens: np.ndarray, slots: np.ndarray, out: np.ndarray) -> None:
        S = S.contiguous()
        done = None
        if S.is_cuda:
            ready = torch.cuda.Event()
            ready.record()
            self.copy_stream.wait_event(ready)
            with torch.cuda.stream(self.copy_stream):
                host = torch.empty(S.shape, dtype=S.dtype, pin_memory=True)
                host.copy_(S, non_blocking=True)
                done = torch.cuda.Event()
                done.record()
            S.record_stream(self.copy_stream)
        else:
            host = S
        hs = host.numpy()
        groups = min(len(lens), 2 * self.threads)
        bounds = np.linspace(0, len(lens), groups + 1).astype(np.int64)
        futures = [self.executor.submit(_align_group, hs[a:b], lens[a:b], slots[a:b], out, k, done) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
        self.in_flight.append((futures, host))
        while len(self.in_flight) > self.depth * len(self.sims):
            for f in self.in_flight.popleft()[0]:
                f.result()

    def _drain(self) -> None:
        while self.in_flight:
            for f in self.in_flight.popleft()[0]:
                f.result()

    def _query(self, src: Source, query: torch.Tensor, sq_query: torch.Tensor, targets: np.ndarray, slots: np.ndarray, out: np.ndarray) -> None:
        order = np.argsort(src.start[targets], kind="stable")  # by row = by length
        targets, slots = targets[order], slots[order]
        lengths = self.emb.lengths[targets]
        for sl in self.batches(lengths, query.shape[0]):
            lens = lengths[sl]
            b = self._batch(src, query, sq_query, src.start[targets[sl]], lens)
            for k, sim in enumerate(self.sims):
                self._dispatch(sim(b), k, lens, slots[sl], out)

    def _query_states(self, q: int) -> tuple[torch.Tensor, torch.Tensor]:
        """float32 residues of the query on the device and their squared norms."""
        x = self.emb.view(q, self.states).to(self.device, non_blocking=True).float()
        return x, (x * x).sum(-1)

    # ----------------------------------------------------------------- API

    def run_all(self, q: int, targets: np.ndarray) -> np.ndarray:
        """(len(targets), len(sims), 2): total DTW score and path length for each similarity."""
        return self.run_many([(q, targets)])[0]

    def run_many(self, items: list[tuple[int, np.ndarray]]) -> list[np.ndarray]:
        """run_all for each (query, targets) of `items`; with embeddings in host memory,
        every target crosses the PCIe bus once for the whole call."""
        items = [(int(q), np.asarray(t, dtype=np.int64)) for q, t in items]
        outs = [np.full((len(t), len(self.sims), 2), np.nan) for _, t in items]
        if self.full is not None:
            for (q, t), out in zip(items, outs):
                if len(t):
                    self._query(self.full, *self._query_states(q), t, np.arange(len(t), dtype=np.int64), out)
        else:
            needed = np.unique(np.concatenate([t for _, t in items])) if items else np.zeros(0, dtype=np.int64)
            needed = needed[np.argsort(self.emb.starts[needed], kind="stable")]
            if len(needed):
                rows = self._ensure_buffer(int(self.emb.lengths[needed].sum()))
                cum = np.cumsum(self.emb.lengths[needed])
                lo = 0
                while lo < len(needed):
                    base = cum[lo - 1] if lo else 0
                    hi = int(np.searchsorted(cum, base + rows, side="right"))
                    part = needed[lo:hi]
                    self._drain()  # keep the pinned copies bounded
                    src = self._load(part)
                    for (q, t), out in zip(items, outs):
                        sel = np.flatnonzero(src.start[t] >= 0)
                        if len(sel):
                            self._query(src, *self._query_states(q), t[sel], sel, out)
                    lo = hi
        self._drain()
        return outs
