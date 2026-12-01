"""Residue and pooled embeddings of one data set for ESM-2, ProtT5 or ESM C (several layers
in one forward pass).

Models: ESM-2 650M through Transformers (facebook/esm2_t33_650M_UR50D), ProtT5-XL half
precision encoder (Rostlab/prot_t5_xl_half_uniref50-enc), ESM C 600M through the esm package.
Poolings: mean, max and first token ("bos"; ProtT5 has no BOS token, its first residue is
used). Layers are stored raw (hidden states after block N) and normalised when read
(store.py): `--layers 1-36` writes esmc_l1 ... esmc_l36, and the representations esmc_l<N>
and esmc_l<N>_raw both read them; pooled vectors are computed here for both variants. For
ESM-2 and ProtT5 the outputs of the blocks are read by forward hooks; layer 0 of ProtT5 is
the output of its token embedding. Without `--layers`, ESM-2 and ProtT5 write their last
hidden state only (stores esm2, prott5).

Throughput:
- batches of sequences sorted by length under a token budget (`--max-tokens`), largest
  first so that an out-of-memory error shows at once (the batch is then split in two);
- mixed precision (float16 for ESM-2 and ProtT5, bfloat16 for ESM C), inference_mode;
- poolings computed on the GPU; device-to-host copies into pinned memory without
  synchronisation, and a writer thread that fills the memory-mapped files while the GPU
  runs the next batch; no torch.cuda.empty_cache() per batch (it synchronises).
Resume: proteins already marked in done.npy are skipped.
"""
from __future__ import annotations

import queue
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .common import BLOCKS, FIRST_LAYER, TRUNCATE, Bench, StopFlag, write_json
from .datasets import Dataset

ESM2_MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
ESMC_MODEL_NAME = "esmc_600m"
PROTT5_MODEL_NAME = "Rostlab/prot_t5_xl_half_uniref50-enc"


class Writer:
    """Memory-mapped outputs of one store, created at the first batch (dimension known then)."""

    def __init__(self, directory: Path, lengths: np.ndarray, meta: dict, raw_pooled: bool):
        self.dir, self.lengths, self.meta, self.raw_pooled = directory, lengths, meta, raw_pooled
        self.offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        self.tokens = self.pooled = self.pooled_raw = None
        self.done = np.load(directory / "done.npy") if (directory / "done.npy").exists() else np.zeros(len(lengths), dtype=bool)
        if (directory / "offsets.npy").exists() and not np.array_equal(np.load(directory / "offsets.npy"), self.offsets):
            raise SystemExit(f"[ERROR] {directory} was written with other lengths (truncation or protein set changed): remove it or use --overwrite")

    def open(self, dim: int) -> None:
        if self.tokens is not None:
            return
        d = self.dir
        d.mkdir(parents=True, exist_ok=True)
        names = ["tokens", "pooled"] + (["pooled_raw"] if self.raw_pooled else [])
        if (d / "tokens.npy").exists():
            arrays = {n: np.load(d / f"{n}.npy", mmap_mode="r+") for n in names}
        else:
            shapes = {"tokens": ((int(self.offsets[-1]), dim), np.float16), "pooled": ((len(self.lengths), 3, dim), np.float32),
                      "pooled_raw": ((len(self.lengths), 3, dim), np.float32)}
            arrays = {n: np.lib.format.open_memmap(d / f"{n}.npy", mode="w+", dtype=shapes[n][1], shape=shapes[n][0]) for n in names}
            np.save(d / "offsets.npy", self.offsets)
        self.tokens, self.pooled = arrays["tokens"], arrays["pooled"]
        self.pooled_raw = arrays.get("pooled_raw")
        write_json(d / "meta.json", {**self.meta, "dim": dim})

    def put(self, index: int, residues: np.ndarray, pooled: np.ndarray, pooled_raw: np.ndarray | None) -> None:
        if residues.shape[0] != self.lengths[index]:
            raise RuntimeError(f"{self.dir.name}: {residues.shape[0]} residues for protein {index}, expected {self.lengths[index]}")
        self.open(residues.shape[1])
        self.tokens[self.offsets[index]:self.offsets[index + 1]] = residues
        self.pooled[index] = pooled
        if pooled_raw is not None:
            self.pooled_raw[index] = pooled_raw
        self.done[index] = True

    def flush(self) -> None:
        if self.tokens is not None:
            self.tokens.flush()
            self.pooled.flush()
            if self.pooled_raw is not None:
                self.pooled_raw.flush()
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self.dir / "done.npy", self.done)


class AsyncSink:
    """Writer thread: receives (event, items) where items are host tensors filled by
    non-blocking copies; waits for the copy event, then writes into the memory maps."""

    def __init__(self, writers: dict[str, Writer], depth: int = 4):
        self.writers = writers
        self.queue: queue.Queue = queue.Queue(maxsize=depth)
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            job = self.queue.get()
            if job is None:
                return
            event, items = job
            try:
                if event is not None:
                    event.synchronize()
                for key, index, residues, pooled, pooled_raw in items:
                    self.writers[key].put(index, residues.numpy(), pooled.numpy(), None if pooled_raw is None else pooled_raw.numpy())
            except BaseException as exc:  # pragma: no cover
                self.error = exc
                return

    def submit(self, event, items) -> None:
        if self.error:
            raise self.error
        self.queue.put((event, items))

    def drain(self) -> None:
        """Waits until every submitted batch is written."""
        self.queue.put(None)
        self.thread.join()
        if self.error:
            raise self.error
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join()
        if self.error:
            raise self.error


def to_host(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    t = t.to(dtype)
    if t.is_cuda:
        host = torch.empty(t.shape, dtype=dtype, pin_memory=True)
        host.copy_(t, non_blocking=True)
        return host
    return t.contiguous()


def poolings(residues: torch.Tensor, bos: torch.Tensor) -> torch.Tensor:
    r = residues.float()
    return torch.stack([r.mean(0), r.max(0).values, bos.float()])


def token_batches(records: list[tuple[int, str]], max_batch: int, max_tokens: int):
    """Records sorted by decreasing length, grouped under a padded-token budget."""
    batch: list[tuple[int, str]] = []
    for record in records:
        if batch and (len(batch) >= max_batch or (len(batch) + 1) * (len(batch[0][1]) + 2) > max_tokens):
            yield batch
            batch = []
        batch.append(record)
    if batch:
        yield batch


class Runner:
    """Model wrapper: forward(batch) -> {store key: (hidden (B, T, d), offset of residue 0, bos index)}."""

    def __init__(self, family: str, layers: list[int], device: torch.device):
        self.family, self.layers, self.device = family, layers, device
        on_gpu = device.type == "cuda"
        self.captured: dict[int, torch.Tensor] = {}
        if family == "esm2":
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(ESM2_MODEL_NAME)
            kwargs = {"torch_dtype": torch.float16} if on_gpu else {}
            try:
                self.model = AutoModel.from_pretrained(ESM2_MODEL_NAME, attn_implementation="sdpa", **kwargs)
                self.attention = "sdpa"
            except (ValueError, TypeError, ImportError):
                self.model = AutoModel.from_pretrained(ESM2_MODEL_NAME, **kwargs)
                self.attention = "eager"
            self.model = self.model.to(device).eval()
            self.ctx = (lambda: torch.autocast(device_type="cuda", dtype=torch.float16)) if on_gpu else nullcontext
        elif family == "prott5":
            from transformers import T5EncoderModel, T5Tokenizer
            self.tokenizer = T5Tokenizer.from_pretrained(PROTT5_MODEL_NAME, do_lower_case=False)
            self.model = T5EncoderModel.from_pretrained(PROTT5_MODEL_NAME, torch_dtype=torch.float16 if on_gpu else torch.float32).to(device).eval()
            self.ctx = (lambda: torch.autocast(device_type="cuda", dtype=torch.float16)) if on_gpu else nullcontext
            self.attention = "eager"
        else:
            from esm.models.esmc import ESMC
            self.model = ESMC.from_pretrained(ESMC_MODEL_NAME, device=device).eval()
            self.ctx = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if on_gpu else nullcontext
            norm = self.model.transformer.norm
            self.norm_weight = norm.weight.detach().float()
            self.norm_eps = float(norm.eps)
            self.attention = "flash" if getattr(self.model, "_use_flash_attn", False) else "sdpa"
        if family != "esmc" and layers:
            blocks = self.model.encoder.layer if family == "esm2" else self.model.encoder.block
            for layer in layers:
                # Layer 0 (ProtT5 only, FIRST_LAYER): output of the token embedding, which the
                # encoder passes to its first block (dropout is the identity in eval mode).
                module = self.model.encoder.embed_tokens if layer == 0 else blocks[layer - 1]
                module.register_forward_hook(self._capture(layer))
            if family == "esm2":
                final = self.model.encoder.emb_layer_norm_after
                self.final_norm = {"weight": final.weight.detach().float().cpu().numpy(), "bias": final.bias.detach().float().cpu().numpy(),
                                   "eps": np.float64(final.eps), "kind": np.array("layer")}
            else:
                final = self.model.encoder.final_layer_norm
                self.final_norm = {"weight": final.weight.detach().float().cpu().numpy(), "eps": np.float64(final.variance_epsilon), "kind": np.array("rms")}
        elif family == "esmc":
            self.final_norm = {"weight": self.norm_weight.cpu().numpy(), "eps": np.float64(self.norm_eps)}

    def _capture(self, layer: int):
        def hook(_module, _inputs, output):
            self.captured[layer] = output[0] if isinstance(output, tuple) else output
        return hook

    def forward(self, seqs: list[str]) -> dict[str, tuple[torch.Tensor, int]]:
        """Hidden states per store key and the column of the first residue (BOS at column 0,
        except ProtT5, which has no BOS: residues start at column 0)."""
        with torch.inference_mode(), self.ctx():
            if self.family == "esm2":
                enc = self.tokenizer(seqs, return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
                enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                out = self.model(**enc).last_hidden_state
                if self.layers:
                    return {f"esm2_l{layer}": (self.captured.pop(layer), 1) for layer in self.layers}
                return {"esm2": (out, 1)}
            if self.family == "prott5":
                spaced = [" ".join(s.replace("U", "X").replace("Z", "X").replace("O", "X").replace("B", "X")) for s in seqs]
                enc = {k: v.to(self.device, non_blocking=True) for k, v in self.tokenizer(spaced, return_tensors="pt", padding=True, add_special_tokens=True).items()}
                out = self.model(**enc).last_hidden_state
                if self.layers:
                    return {f"prott5_l{layer}": (self.captured.pop(layer), 0) for layer in self.layers}
                return {"prott5": (out, 0)}
            tokens = self.model._tokenize(seqs).to(self.device)
            out = self.model(sequence_tokens=tokens)
            return {f"esmc_l{layer}": (out.hidden_states[layer - 1], 1) for layer in self.layers}


def run(dataset: str, family: str, layers: list[int], data: str | None, device_name: str, max_batch: int, max_tokens: int, limit: int, overwrite: bool) -> int:
    from .common import torch_device
    ds = Dataset(dataset, data)
    proteins = ds.proteins()
    device = torch_device(device_name)
    lengths = ds.lengths(family)
    if family == "esmc" and not layers:
        raise SystemExit("[ERROR] ESM C: give --layers (e.g. 20-36)")
    if any(not FIRST_LAYER[family] <= layer <= BLOCKS[family] for layer in layers):
        raise SystemExit(f"[ERROR] {family}: layers {FIRST_LAYER[family]} to {BLOCKS[family]}")
    layered = bool(layers)
    keys = [f"{family}_l{layer}" for layer in layers] if layered else [family]
    stop = StopFlag()
    writers: dict[str, Writer] = {}
    for key in keys:
        directory = ds.dir / "embeddings" / key
        if overwrite:
            for name in ("tokens.npy", "pooled.npy", "pooled_raw.npy", "offsets.npy", "done.npy", "meta.json", "final_norm.npz"):
                (directory / name).unlink(missing_ok=True)
        meta = {"family": family, "layer": int(key.split("_l")[1]) if layered else None, "tokens": "raw" if layered else "output",
                "truncation": TRUNCATE[family], "proteins": len(proteins), "dataset": dataset, "part": "all"}
        writers[key] = Writer(directory, lengths, meta, raw_pooled=layered)
    pending = ~np.logical_and.reduce([w.done for w in writers.values()])
    if limit:
        pending[limit:] = False
    seqs = proteins["sequence"].tolist()
    records = sorted(((int(i), seqs[i][:lengths[i]]) for i in np.flatnonzero(pending)), key=lambda r: -len(r[1]))
    runner = Runner(family, layers, device)
    if layered:
        from .store import FinalNorm
        final_norm = FinalNorm(runner.final_norm["weight"], float(runner.final_norm["eps"]), runner.final_norm.get("bias"), str(runner.final_norm.get("kind", "layer")))
        for w in writers.values():
            w.dir.mkdir(parents=True, exist_ok=True)
            np.savez(w.dir / "final_norm.npz", **runner.final_norm)
    print(f"[INFO] {dataset} {family} ({', '.join(keys)}): {len(records)} proteins to embed on {device}, attention {runner.attention}, "
          f"truncation {TRUNCATE[family] or 'none'}, token budget {max_tokens}", flush=True)
    bench = Bench(ds.dir.parent, f"embed_{family}", dataset, ",".join(keys), "residues", str(device))
    sink = AsyncSink(writers)
    work = list(token_batches(records, max_batch, max_tokens))
    last_flush, done = time.time(), 0
    while work:
        batch = work.pop(0)
        try:
            hidden_by_key = runner.forward([s for _, s in batch])
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(batch) // 2
            work[:0] = [batch[:half], batch[half:]]
            print(f"[WARN] out of memory on {len(batch)} sequences of up to {len(batch[0][1])} residues: batch split", flush=True)
            continue
        items = []
        for key, (hidden, first) in hidden_by_key.items():
            for row, (index, seq) in enumerate(batch):
                residues = hidden[row, first:first + len(seq)]
                bos = hidden[row, 0]
                if layered:
                    pooled, pooled_raw = poolings(final_norm.torch(residues), final_norm.torch(bos[None])[0]), poolings(residues, bos)
                else:
                    pooled, pooled_raw = poolings(residues, bos), None
                items.append((key, index, to_host(residues, torch.float16), to_host(pooled, torch.float32), None if pooled_raw is None else to_host(pooled_raw, torch.float32)))
        event = None
        if device.type == "cuda":
            event = torch.cuda.Event()
            event.record()
        sink.submit(event, items)
        done += len(batch)
        bench.add(sum(len(s) for _, s in batch))
        if time.time() - last_flush > 120 or stop or not work:
            sink.drain()
            for w in writers.values():
                w.flush()
            last_flush = time.time()
            print(f"[INFO] {done}/{len(records)} proteins, {bench.rate():.0f} residues/s", flush=True)
        if stop:
            sink.close()
            print("[WARN] SIGTERM: progress saved, rerun the same command to resume", flush=True)
            return 143
    sink.close()
    for w in writers.values():
        w.flush()
    bench.close(note=f"attention={runner.attention},max_tokens={max_tokens}")
    return 0
