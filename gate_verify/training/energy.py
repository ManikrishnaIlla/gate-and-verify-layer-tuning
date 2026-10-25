"""
GPU energy measurement: sample the board power in a background thread and integrate it over the run.

What it measures and what it does not:
  * GPU board power only (not CPU, RAM, disk or the data center). Report it as "GPU energy".
  * On a GPU shared with other users the reading includes THEIR work. The sampler therefore also records
    the largest number of other processes it saw on the card, and the idle power taken before the run.
    Treat energy as clean only when `other_processes_max == 0`.
  * NVML numbers the physical cards. When CUDA_VISIBLE_DEVICES is set, torch's cuda:0 is not NVML's index 0,
    so `physical_gpu_index` maps one to the other (the same mix-up that made peak memory read the wrong card).
Without pynvml (or on CPU) the sampler is disabled and reports `available: False`; nothing else changes.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple, Union


def physical_gpu_index(logical: int, visible: Optional[str] = None) -> Union[int, str]:
    """Map torch's logical cuda index to NVML's physical index (or a GPU/MIG uuid string)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") if visible is None else visible
    if not visible:
        return logical
    items = [x.strip() for x in visible.split(",") if x.strip()]
    if logical >= len(items):
        return logical
    item = items[logical]
    return int(item) if item.isdigit() else item


def _nvml_readers(index: Union[int, str]) -> Tuple[Callable[[], float], Callable[[], int], str]:
    import pynvml  # noqa: WPS433 (optional dependency)

    pynvml.nvmlInit()
    handle = (pynvml.nvmlDeviceGetHandleByIndex(index) if isinstance(index, int)
              else pynvml.nvmlDeviceGetHandleByUUID(index.encode()))
    name = pynvml.nvmlDeviceGetName(handle)
    name = name.decode() if isinstance(name, bytes) else str(name)

    def power_w() -> float:
        return pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0

    def others() -> int:
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        except Exception:
            return -1
        return sum(1 for p in procs if p.pid != os.getpid())

    return power_w, others, name


class EnergySampler:
    def __init__(self, power_reader: Optional[Callable[[], float]] = None,
                 process_counter: Optional[Callable[[], int]] = None, interval_s: float = 1.0,
                 name: str = "injected") -> None:
        self.interval_s = interval_s
        self.name = name
        self.available = power_reader is not None
        self.reason = "" if self.available else "no power reader"
        self._power, self._others = power_reader, process_counter
        self._samples: List[Tuple[float, float]] = []
        self._others_max = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.idle_power_w: Optional[float] = None

    @classmethod
    def for_device(cls, device, interval_s: float = 1.0) -> "EnergySampler":
        """Sampler for a torch.device; disabled (available=False) on CPU or when NVML is missing."""
        if getattr(device, "type", "cpu") != "cuda":
            s = cls(interval_s=interval_s)
            s.reason = "not a CUDA device"
            return s
        try:
            logical = device.index if device.index is not None else 0
            power, others, name = _nvml_readers(physical_gpu_index(logical))
            return cls(power, others, interval_s, name)
        except Exception as e:  # pynvml missing, no driver, bad index ...
            s = cls(interval_s=interval_s)
            s.reason = f"{type(e).__name__}: {e}"
            return s

    def measure_idle(self, seconds: float = 3.0, n: int = 6) -> Optional[float]:
        """Mean power before the run starts. On a shared card this is other people's load, not zero."""
        if not self.available:
            return None
        vals = []
        for _ in range(n):
            vals.append(self._power())
            time.sleep(seconds / n)
        self.idle_power_w = sum(vals) / len(vals)
        return self.idle_power_w

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._samples.append((time.time(), float(self._power())))
                if self._others is not None:
                    self._others_max = max(self._others_max, int(self._others()))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if not self.available:
            return
        self._samples, self._others_max = [], 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None
        if not self.available:
            return {"available": False, "reason": self.reason}
        s = self._samples
        energy = sum((s[i][0] - s[i - 1][0]) * (s[i][1] + s[i - 1][1]) / 2.0 for i in range(1, len(s)))
        seconds = s[-1][0] - s[0][0] if len(s) > 1 else 0.0
        return {"available": True, "gpu": self.name, "gpu_energy_j": energy, "seconds": seconds,
                "mean_power_w": energy / seconds if seconds > 0 else None, "samples": len(s),
                "interval_s": self.interval_s, "idle_power_w": self.idle_power_w,
                "other_processes_max": self._others_max}