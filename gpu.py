"""Opt-in DCGM SM activity for the three physical GPUs on a local reference node."""

from uuid import uuid4
from statistics import median
from threading import Event, Thread
import time
from time import monotonic_ns as clock

IDS = range(3)


class Sensor:
    def __init__(self):
        import pydcgm

        self.key = "sm_active"
        self.period = 100_000_000
        self.rows = {i: [] for i in IDS}
        self.done = Event()
        self.error = None
        self.closed = False
        self.offsets = []
        self.polls = []
        self.h = self.fg = self.group = None
        self.name = "graphcot_" + uuid4().hex
        try:
            self.h = pydcgm.DcgmHandle(ipAddress="127.0.0.1")
            self.group = self.h.GetSystem().GetEmptyGroup(self.name + "_gpu")
            for i in IDS:
                self.group.AddGpu(i)
            self.fg = pydcgm.DcgmFieldGroup(self.h, self.name + "_sm", [1002])
            self.group.samples.WatchFields(self.fg, 100000, 20, 0)
            self.worker = Thread(target=self._watch, daemon=True)
            self.worker.start()
        except BaseException:
            self._release()
            raise

    def _watch(self):
        try:
            while not self.done.is_set():
                z = clock()
                if self.key == "sm_active":
                    wall = time.time_ns()
                    off = (z + clock()) // 2 - wall
                    self.offsets.append(off)
                    vals = self.group.samples.GetLatest(self.fg).values
                    for i in IDS:
                        if i not in vals or 1002 not in vals[i]:
                            continue
                        v = vals[i][1002].values[-1]
                        if not v.ts or v.isBlank:
                            continue
                        ts = v.ts * 1000 + self.offsets[0]
                        if not self.rows[i] or ts > self.rows[i][-1][0]:
                            self.rows[i].append(
                                (ts, v.value if 0 <= v.value <= 1 else None)
                            )
                self.polls.append(clock() - z)
                self.done.wait(max(0.01, 0.02 - (clock() - z) / 1e9))
        except Exception as exc:
            self.error = type(exc).__name__

    def _release(self):
        try:
            if self.fg is not None:
                self.fg.Delete()
        finally:
            try:
                if self.group is not None:
                    self.group.Delete()
            finally:
                if self.h is not None:
                    self.h.Shutdown()

    def close(self):
        if not self.closed:
            self.done.set()
            self.worker.join()
            self.closed = True
            try:
                self.group.samples.UnwatchFields(self.fg)
            finally:
                self._release()

    def inspect(self):
        info = {}
        for i, rows in self.rows.items():
            ds = sorted((b[0] - a[0]) / 1e6 for a, b in zip(rows, rows[1:]))
            info[i] = [
                len(ds),
                median(ds) if ds else None,
                ds[int(0.95 * len(ds))] if ds else None,
                max((v for _, v in rows if v is not None), default=None),
            ]
        return dict(
            source=self.key,
            devices=info,
            error=self.error,
            offset_drift_ns=max(self.offsets, default=0) - min(self.offsets, default=0),
        )

    def extract(self, r):
        out = []
        for i, rows in self.rows.items():
            series = rows.copy()
            start = max(
                (j for j, x in enumerate(series) if x[0] <= r["start"]), default=0
            )
            for ts, val in series[start:]:
                out.append(
                    dict(
                        run_id=r["run_id"],
                        ts_ns=ts - r["start"],
                        gpu_id=i,
                        **{self.key: val},
                    )
                )
                if ts >= r["end"]:
                    break
        return out


def observe(s):
    deadline = clock() + s.period * 39
    while min(map(len, s.rows.values())) < 33 and not s.error and clock() < deadline:
        time.sleep(0.04)
    proof = s.inspect()
    period = s.period / 1e6
    proof["pass"] = (
        not s.error
        and proof["offset_drift_ns"] < 1_000_000
        and all(
            n >= 30
            and 0.9 * period <= m <= 1.1 * period
            and p <= 1.5 * period
            and v is not None
            for n, m, p, v in proof["devices"].values()
        )
        and all(v is not None for a in s.rows.values() for _, v in a)
    )
    return proof
