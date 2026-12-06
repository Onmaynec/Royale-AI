"""Ограниченная телеметрия длительности этапов, без сетевых обращений."""
from __future__ import annotations

from contextlib import contextmanager
import math
import time
import sys
from pathlib import Path
from statistics import median

MAX_SAMPLES = 10_000


def percentile(values, fraction):
    if not values:
        return None
    ordered=sorted(values)
    return round(ordered[max(0,math.ceil(fraction*len(ordered))-1)],3)


class StageProfiler:
    def __init__(self):
        self.started=time.perf_counter()
        self.cpu_started=time.process_time()
        self.samples: dict[str,list[float]]={}
        self.counts: dict[str,int]={}
        self.input_bytes=0
        self.pixels=0

    @contextmanager
    def measure(self, name):
        start=time.perf_counter()
        try:
            yield
        finally:
            self.record(name,(time.perf_counter()-start)*1000)

    def record(self,name,milliseconds):
        if not math.isfinite(milliseconds) or milliseconds<0:
            raise ValueError("Некорректная длительность.")
        self.counts[name]=self.counts.get(name,0)+1
        values=self.samples.setdefault(name,[])
        if len(values)<MAX_SAMPLES:
            values.append(milliseconds)

    def input(self,bytes_count,pixels):
        self.input_bytes+=bytes_count
        self.pixels+=pixels

    def report(self,*,storage=None):
        elapsed=time.perf_counter()-self.started
        cpu=time.process_time()-self.cpu_started
        stages={name:{"count":self.counts[name],"sampled":len(values),
                      "p50_ms":round(median(values),3),"p95_ms":percentile(values,.95),
                      "max_ms":round(max(values),3)}
                for name,values in sorted(self.samples.items()) if values}
        rss=None
        if sys.platform != "win32":
            try:
                import resource
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                rss=int(peak if sys.platform=="darwin" else peak*1024)
            except (ImportError,AttributeError):
                pass
        stored=None
        if storage is not None:
            stored=sum(p.stat().st_size for p in Path(storage).rglob("*") if p.is_file() and not p.is_symlink())
        return {"schema":1,"backend":"cpu_numpy_opencv","gpu_used":False,
                "elapsed_seconds":round(elapsed,4),"cpu_seconds":round(cpu,4),
                "mean_process_cpu_percent":round(100*cpu/elapsed,2) if elapsed else None,
                "process_peak_rss_bytes":rss,"input_bytes":self.input_bytes,
                "input_pixels":self.pixels,"storage_bytes_before_summary":stored,"stages":stages,
                "notes":"p95 nearest-rank; RSS lifetime peak where available; CPU percentage can exceed 100%."}
