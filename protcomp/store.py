"""Storage of the residue embeddings of one data set, a handful of large files per store
(few big memory-mapped files rather than one per protein).

<dataset>/embeddings/<store>/
  tokens.npy       float16 (total residues, dim): residues of all proteins, concatenated
  offsets.npy      int64 (proteins + 1): rows of protein i are tokens[offsets[i]:offsets[i + 1]]
  pooled.npy       float32 (proteins, 3, dim): mean, max and BOS poolings of the representation
  pooled_raw.npy   layer stores only: the same poolings of the raw hidden states
  done.npy         bool (proteins): proteins written (resume after an interruption)
  final_norm.npz   layer stores only: final normalisation of the model (weight, eps, and
                   `kind`: "layer" for the LayerNorm of ESM C, without bias, and of ESM-2,
                   with `bias`; "rms" for the RMS normalisation of the T5 encoder)
  meta.json        family, layer, dimension, truncation, `tokens` (what tokens.npy holds)

`tokens` is "output" for the stores esm2 and prott5 (last hidden state) and "raw" for the
layer stores (hidden states after block N, before any normalisation): the normalised variant
<model>_l<N> applies the final normalisation when loading, so that both variants cost one
store.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import Rep


class EmbeddingStore:
    def __init__(self, dataset_dir: Path, rep: Rep):
        self.rep = rep
        self.dir = Path(dataset_dir) / "embeddings" / rep.store

    def complete(self) -> bool:
        done = self.dir / "done.npy"
        return (self.dir / "meta.json").exists() and done.exists() and bool(np.load(done).all())

    def require(self, part: str = "all") -> "EmbeddingStore":
        """`part`: part of the data set the caller reads ("all", or "tuning" for SCOPe40)."""
        if not self.complete():
            raise SystemExit(f"[ERROR] {self.rep.key}: embeddings missing or incomplete in {self.dir}")
        meta = self.meta()
        tokens = meta.get("tokens", "norm" if self.rep.family == "esmc" else "output")
        if self.rep.layer is not None and not self.rep.norm and tokens != "raw":
            raise SystemExit(f"[ERROR] {self.rep.key}: {self.dir} holds normalised states, the raw variant is not available")
        stored = meta.get("part", "all")
        if stored != "all" and stored != part:
            raise SystemExit(f"[ERROR] {self.rep.key}: {self.dir} only holds the {stored} part, {part} requested")
        return self

    def meta(self) -> dict:
        return json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))

    @property
    def needs_norm(self) -> bool:
        return self.rep.layer is not None and self.rep.norm and self.meta().get("tokens") == "raw"

    def offsets(self) -> np.ndarray:
        return np.load(self.dir / "offsets.npy")

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets()).astype(np.int64)

    def tokens(self) -> np.ndarray:
        return np.load(self.dir / "tokens.npy", mmap_mode="r")

    def norm_params(self) -> "FinalNorm":
        with np.load(self.dir / "final_norm.npz") as f:
            return FinalNorm(f["weight"].astype(np.float32), float(f["eps"]), f["bias"].astype(np.float32) if "bias" in f else None,
                             str(f["kind"]) if "kind" in f else "layer")

    def pooled(self) -> np.ndarray:
        name = "pooled_raw.npy" if self.rep.layer is not None and not self.rep.norm else "pooled.npy"
        return np.load(self.dir / name)

    def residues(self, index: int, tokens: np.ndarray | None = None, offsets: np.ndarray | None = None) -> np.ndarray:
        """float32 residues of one protein, normalised if the representation asks for it."""
        tokens = self.tokens() if tokens is None else tokens
        offsets = self.offsets() if offsets is None else offsets
        x = np.asarray(tokens[offsets[index]:offsets[index + 1]], dtype=np.float32)
        if self.needs_norm:
            x = self.norm_params().numpy(x)
        return x

    def device_cache(self, device, subset: np.ndarray | None = None, chunk_rows: int = 1 << 18):
        """Residues of every protein (or of `subset`, in that order) as float16 views of one
        tensor on `device`: list of (L_i, dim) tensors. Loaded in chunks straight from the
        memory map (no per-protein Python conversion), normalised on the device if needed.
        Float16 is the storage type, so the raw values are exact."""
        import torch
        tokens, offsets = self.tokens(), self.offsets()
        if subset is None:
            starts, stops = offsets[:-1], offsets[1:]
        else:
            starts, stops = offsets[subset], offsets[subset + 1]
        lengths = (stops - starts).astype(np.int64)
        new_offsets = np.concatenate([[0], np.cumsum(lengths)])
        total, dim = int(new_offsets[-1]), tokens.shape[1]
        out = torch.empty((total, dim), dtype=torch.float16, device=device)
        norm = self.norm_params() if self.needs_norm else None
        # Contiguous runs of source rows, copied chunk by chunk through pinned memory.
        pos = 0
        run_start = 0
        while run_start < len(starts):
            run_stop = run_start + 1
            while run_stop < len(starts) and starts[run_stop] == stops[run_stop - 1] and stops[run_stop] - starts[run_start] < chunk_rows:
                run_stop += 1
            a, b = int(starts[run_start]), int(stops[run_stop - 1])
            block = torch.from_numpy(np.array(tokens[a:b]))  # writable copy (the memory map is read only)
            if device.type == "cuda":
                block = block.pin_memory().to(device, non_blocking=True)
            if norm is not None:
                block = norm.torch(block.float()).half()
            out[pos:pos + (b - a)] = block
            pos += b - a
            run_start = run_stop
        return [out[new_offsets[i]:new_offsets[i + 1]] for i in range(len(lengths))], lengths


class FinalNorm:
    """Final normalisation of a model, applied to raw hidden states when reading.
    kind "layer": (x - mean) / sqrt(var + eps) * weight (+ bias), the LayerNorm of ESM C
    (no bias) and of ESM-2 (emb_layer_norm_after); kind "rms": x / sqrt(mean(x^2) + eps) *
    weight, the T5LayerNorm of ProtT5 (no centring, no bias). Computed in float32."""

    def __init__(self, weight: np.ndarray, eps: float, bias: np.ndarray | None = None, kind: str = "layer"):
        if kind not in ("layer", "rms"):
            raise ValueError(kind)
        self.weight, self.eps, self.bias, self.kind = weight, eps, bias, kind
        self._torch: dict = {}

    def numpy(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        if self.kind == "rms":
            y = x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + self.eps) * self.weight
        else:
            y = layer_norm_np(x, self.weight, self.eps)
            if self.bias is not None:
                y = y + self.bias
        return y.astype(np.float32)

    def torch(self, x):
        import torch
        key = str(x.device)
        if key not in self._torch:
            self._torch[key] = (torch.as_tensor(self.weight, device=x.device), None if self.bias is None else torch.as_tensor(self.bias, device=x.device))
        weight, bias = self._torch[key]
        x = x.float()
        if self.kind == "rms":
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * weight
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, self.eps)


def layer_norm_np(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """LayerNorm without bias (final norm of ESM C), float32."""
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps) * weight).astype(np.float32)
