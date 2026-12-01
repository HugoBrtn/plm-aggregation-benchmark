"""Resources of one step: wall time, CPU time, memory, GPU use and GPU energy (cost of the benchmark).

    python -m protcomp.monitor [--label L] [--category C] -- <command...>

Started by run.sh for every step (protcomp command or external tool). It runs the command
as its child, forwards SIGTERM and SIGINT to it, samples the process tree every
`--interval` seconds and, when the command ends, appends one line to
<data>/logs/resources.tsv:

- wall time; user and system CPU time of the whole tree (getrusage of the waited children,
  so the processes that the command itself waited for are included); allocated cores
  (Slurm or CPU affinity) and CPU use = CPU time / (wall x cores);
- memory: peak of the summed proportional set size (Pss, /proc/<pid>/smaps_rollup; shared
  pages split between the processes that map them, so forked workers are not counted
  several times) and of the summed resident size of the tree, both sampled; peak resident
  size of the largest single child (ru_maxrss);
- GPU (the devices of CUDA_VISIBLE_DEVICES, all of them if unset): model, mean
  utilisation, peak used memory, mean power and energy. The energy is the difference of
  NVML's total energy counter when the driver provides it (pynvml), otherwise the
  integral of the sampled power draw (nvidia-smi); the method is recorded. The GPU is
  assumed to be dedicated to the step;
- context: step id (PROTCOMP_STEP_ID, also given to the command, so that the lines of
  bench.tsv can be joined), command and arguments, category (preparation, comparison or
  other; inferred from the command, or --category), status and exit
  code, Slurm job id and restart count, host, CPU model, software versions.
Only the standard library is needed (pynvml is optional).
"""
from __future__ import annotations

import argparse
import os
import platform
import resource
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

COLUMNS = ("step_id", "label", "category", "status", "exit_code", "started_at", "ended_at", "wall_s", "user_s", "sys_s", "cpu_s", "cores", "cpu_use",
           "pss_peak_gb", "rss_peak_gb", "rss_peak_single_gb", "gpu_count", "gpu_name", "gpu_util_mean", "gpu_mem_peak_gb", "gpu_power_mean_w",
           "gpu_energy_wh", "gpu_energy_method", "samples", "job_id", "restart", "host", "cpu_model", "versions", "command")

CATEGORY = {"embed": "preparation", "scope-evaluate": "other", "scope-evaluate-tools": "other", "pairs-analyze": "other", "scope-dtw-merge": "other",
            "select": "other"}


def category_of(label: str) -> str:
    if label in CATEGORY:
        return CATEGORY[label]
    if label.startswith(("scope-", "pairs-", "uscg-")):
        return "comparison"
    return "other"


def cores() -> int:
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        if os.environ.get(var, "").isdigit():
            return int(os.environ[var])
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover
        return os.cpu_count() or 1


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def versions() -> str:
    out = [f"python={platform.python_version()}"]
    for name in ("torch", "transformers", "esm", "numba"):
        mod = sys.modules.get(name)
        if mod is None:
            continue
        out.append(f"{name}={getattr(mod, '__version__', '?')}")
    return ",".join(out)


def tree(root: int) -> list[int]:
    """root and its live descendants (one pass over /proc)."""
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as handle:
                stat = handle.read()
        except OSError:
            continue
        ppid = int(stat[stat.rindex(b")") + 2:].split()[1])
        children.setdefault(ppid, []).append(int(entry))
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo.extend(children.get(pid, ()))
    return out


def memory_kb(pid: int) -> tuple[int, int]:
    """(Pss, Rss) in kB; Pss falls back to Rss when smaps_rollup is unreadable."""
    rss = pss = 0
    try:
        with open(f"/proc/{pid}/smaps_rollup") as handle:
            for line in handle:
                if line.startswith("Rss:"):
                    rss = int(line.split()[1])
                elif line.startswith("Pss:"):
                    pss = int(line.split()[1])
        return pss or rss, rss
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/statm") as handle:
            rss = int(handle.read().split()[1]) * (os.sysconf("SC_PAGE_SIZE") // 1024)
    except OSError:
        return 0, 0
    return rss, rss


class Gpus:
    """Sampling of the visible GPUs through pynvml, or nvidia-smi if pynvml is absent."""

    def __init__(self):
        self.nvml, self.handles, self.names, self.energy0 = None, [], [], None
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.wanted = None if visible in (None, "") else [v.strip() for v in visible.split(",") if v.strip()]
        try:
            import pynvml
            pynvml.nvmlInit()
            n = pynvml.nvmlDeviceGetCount()
            for i in range(n):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                uid = pynvml.nvmlDeviceGetUUID(h)
                uid = uid.decode() if isinstance(uid, bytes) else uid
                if self.wanted is None or str(i) in self.wanted or uid in self.wanted:
                    name = pynvml.nvmlDeviceGetName(h)
                    self.handles.append(h)
                    self.names.append(name.decode() if isinstance(name, bytes) else name)
            self.nvml = pynvml
            try:
                self.energy0 = [pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.handles]  # mJ
            except Exception:
                self.energy0 = None
        except Exception:
            self.nvml = None
            rows = self._smi()
            self.names = [r[2] for r in rows] if rows else []
        self.available = bool(self.names)

    def _smi(self) -> list[list[str]]:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        rows = [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]
        return [r for r in rows if len(r) >= 6 and (self.wanted is None or r[0] in self.wanted or r[1] in self.wanted)]

    def sample(self) -> list[tuple[float, float, float]]:
        """(utilisation %, used memory GiB, power W) per GPU."""
        out = []
        if self.nvml is not None:
            for h in self.handles:
                try:
                    util = self.nvml.nvmlDeviceGetUtilizationRates(h).gpu
                    mem = self.nvml.nvmlDeviceGetMemoryInfo(h).used / 2 ** 30
                    power = self.nvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                    out.append((float(util), float(mem), float(power)))
                except Exception:
                    pass
            return out

        def num(x):
            try:
                return float(x)
            except ValueError:
                return float("nan")
        return [(num(r[3]), num(r[4]) / 1024.0, num(r[5])) for r in self._smi()]

    def energy_wh(self) -> float | None:
        if self.nvml is None or self.energy0 is None:
            return None
        try:
            now = [self.nvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.handles]
        except Exception:
            return None
        return sum(b - a for a, b in zip(self.energy0, now)) / 3.6e6


class Sampler(threading.Thread):
    def __init__(self, pid: int, interval: float):
        super().__init__(daemon=True)
        self.pid, self.interval = pid, interval
        self.stop_event = threading.Event()
        self.pss_peak = self.rss_peak = 0
        self.gpus = Gpus()
        self.util: list[float] = []
        self.power: list[float] = []
        self.mem_peak = 0.0
        self.samples = 0
        self.energy_integral = 0.0  # J
        self._last = None

    def run(self) -> None:
        while not self.stop_event.is_set():
            self.once()
            self.stop_event.wait(self.interval)

    def once(self) -> None:
        pss = rss = 0
        for pid in tree(self.pid):
            a, b = memory_kb(pid)
            pss += a
            rss += b
        self.pss_peak, self.rss_peak = max(self.pss_peak, pss), max(self.rss_peak, rss)
        if self.gpus.available:
            values = self.gpus.sample()
            if values:
                now = time.monotonic()
                total_power = sum(v[2] for v in values if v[2] == v[2])
                if self._last is not None:
                    t, p = self._last
                    self.energy_integral += 0.5 * (p + total_power) * (now - t)
                self._last = (now, total_power)
                self.util.append(sum(v[0] for v in values) / len(values))
                self.power.append(total_power)
                self.mem_peak = max(self.mem_peak, max(v[1] for v in values))
        self.samples += 1


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8") as handle:
        if new:
            handle.write("\t".join(COLUMNS) + "\n")
        handle.write("\t".join(str(row.get(c, "")).replace("\t", " ").replace("\n", " ") for c in COLUMNS) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default=None, help="Step name (default: the protcomp command, or the program name)")
    parser.add_argument("--category", default=None, help="preparation, comparison, tuning, check or other (default: inferred)")
    parser.add_argument("--interval", type=float, default=float(os.environ.get("MONITOR_INTERVAL", 1.0)))
    parser.add_argument("--out", type=Path, default=None, help="Default <PROTCOMP_DATA>/logs/resources.tsv")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command")
    if args.label:
        label = args.label
    elif command[1:3] == ["-m", "protcomp"] and len(command) > 3:
        label = command[3]
    else:
        label = Path(command[0]).name
    out = args.out or Path(os.environ.get("PROTCOMP_DATA", Path(__file__).resolve().parents[1] / "data")) / "logs" / "resources.tsv"
    step_id = os.environ.get("PROTCOMP_STEP_ID") or uuid.uuid4().hex[:12]
    env = {**os.environ, "PROTCOMP_STEP_ID": step_id}
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.monotonic()
    child = subprocess.Popen(command, env=env)

    def forward(signum, _frame):
        try:
            child.send_signal(signum)
        except ProcessLookupError:
            pass
    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    sampler = Sampler(child.pid, args.interval)
    sampler.start()
    while True:
        try:
            code = child.wait()
            break
        except InterruptedError:  # pragma: no cover
            continue
    sampler.stop_event.set()
    sampler.join(timeout=10)
    wall = time.monotonic() - t0
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    n_cores = cores()
    energy = sampler.gpus.energy_wh()
    method = "nvml_counter" if energy is not None else ("power_integral" if sampler.power else "")
    if energy is None and sampler.power:
        energy = sampler.energy_integral / 3600.0
    status = "OK" if code == 0 else ("INTERRUPTED" if code in (143, -signal.SIGTERM) else "FAILED")
    row = {"step_id": step_id, "label": label, "category": args.category or category_of(label), "status": status, "exit_code": code,
           "started_at": started, "ended_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wall_s": f"{wall:.1f}", "user_s": f"{usage.ru_utime:.1f}",
           "sys_s": f"{usage.ru_stime:.1f}", "cpu_s": f"{usage.ru_utime + usage.ru_stime:.1f}", "cores": n_cores,
           "cpu_use": f"{(usage.ru_utime + usage.ru_stime) / max(wall * n_cores, 1e-9):.3f}", "pss_peak_gb": f"{sampler.pss_peak / 2 ** 20:.2f}",
           "rss_peak_gb": f"{sampler.rss_peak / 2 ** 20:.2f}", "rss_peak_single_gb": f"{usage.ru_maxrss / 2 ** 20:.2f}",
           "gpu_count": len(sampler.gpus.names), "gpu_name": ";".join(sorted(set(sampler.gpus.names))),
           "gpu_util_mean": f"{sum(sampler.util) / len(sampler.util):.1f}" if sampler.util else "",
           "gpu_mem_peak_gb": f"{sampler.mem_peak:.2f}" if sampler.util else "",
           "gpu_power_mean_w": f"{sum(sampler.power) / len(sampler.power):.1f}" if sampler.power else "",
           "gpu_energy_wh": f"{energy:.3f}" if energy is not None else "", "gpu_energy_method": method, "samples": sampler.samples,
           "job_id": os.environ.get("SLURM_JOB_ID", ""), "restart": os.environ.get("SLURM_RESTART_COUNT", "0"), "host": socket.gethostname(),
           "cpu_model": cpu_model(), "versions": os.environ.get("PROTCOMP_VERSIONS", versions()), "command": " ".join(command)}
    append_row(out, row)
    print(f"[RESOURCES] {label}: {status}, {wall:.0f} s, CPU {usage.ru_utime + usage.ru_stime:.0f} s on {n_cores} cores, Pss {sampler.pss_peak / 2 ** 20:.1f} GB"
          + (f", GPU {row['gpu_util_mean']} % {row['gpu_mem_peak_gb']} GB {row['gpu_energy_wh']} Wh ({method})" if sampler.util else ""), flush=True)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    raise SystemExit(main())
