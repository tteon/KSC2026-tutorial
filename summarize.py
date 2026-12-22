"""Phase 2. Attribute exclusive critical path time for one agent."""

from collections import Counter
import json
from math import isfinite
from statistics import median

TYPES = ("queue_wait", "prefill", "decode", "tool_call", "neo4j_query", "bolt_rtt")
SPAN_TYPES = ("agent_step", *TYPES)
ORDER = ("off1", "on", "off2")
CONFIG = dict(
    concurrency=1,
    hop_depth=3,
    via_hub=False,
    neo4j_cache="warm",
    kv_capacity=1073741824,
)


def require(test, message):
    if not test:
        raise ValueError(message)


def placement(call):
    start, first, last, end = (call[k] for k in ("start", "first", "last", "end"))
    require(0 <= start <= first <= last <= end, "stream bounds")
    times = [call[k] for k in ("queue", "prefill", "generation")]
    require(
        all(type(t) in (int, float) and isfinite(t) and t >= 0 for t in times),
        "engine duration",
    )
    require(sum(times) * 1e6 <= end - start, "engine sum exceeds request wall")
    q, p, _ = [round(t * 1e6) for t in times]
    require(first - p - q >= start, "anchored interval outside request")
    return ((first - p - q, first - p), (first - p, first), (first, last))


def materialize(record):
    rows = []
    base = record["start"]

    def add(turn, kind, begin, end, sid, parent=None, **attrs):
        require(base <= begin <= end <= record["end"], "span bounds")
        rows.append(
            dict(
                run_id=record["run_id"],
                agent_id=0,
                turn=turn,
                span_type=kind,
                t_start_ns=begin - base,
                t_end_ns=end - base,
                attrs=json.dumps(attrs),
                span_id=sid,
                parent_span_id=parent,
            )
        )

    for i, call in enumerate(record["calls"], 1):
        intervals = placement(call)
        tools = [t for t in record["tools"] if t["turn"] == i]
        require(
            tools and all(t["start"] >= call["end"] for t in tools),
            "missing or early tool",
        )
        require(len({t["op"] for t in tools}) == len(tools), "duplicate function")
        add(i, "agent_step", call["start"], max(t["stop"] for t in tools), f"t{i}")
        for k, (a, b) in zip(TYPES[:3], intervals, strict=True):
            attrs = {"anchored": True} if k != "decode" else {}
            if k == "prefill":
                attrs.update(prompt_tokens=call["prompt"], cached_tokens=call["cached"])
            if k == "decode":
                attrs.update(generated_tokens=call["generated"])
            add(i, k, a, b, f"t{i}.{k}", f"t{i}", **attrs)
    for tool in record["tools"]:
        i = tool["turn"]
        op = tool["op"]
        require(
            bool(tool["queries"]) == (op != "finish"),
            "graph function requires a query",
        )
        parent = f"t{i}.{op}"
        add(i, "tool_call", tool["start"], tool["stop"], parent, f"t{i}")
        last = tool["start"]
        for j, db in enumerate(tool["queries"], 1):
            require(db["start"] >= last, "nonserial window reads")
            last = db["stop"]
            suffix = str(j) if j > 1 else ""
            a, b = db["start"], db["stop"]
            require(tool["start"] <= a <= b <= tool["stop"], "query outside tool")
            ms = [db["server_available_ms"], db["server_consumed_ms"]]
            require(
                all(type(t) is int and t >= 0 for t in ms),
                "missing or negative server duration",
            )
            residual = b - a - sum(ms) * 1_000_000
            require(
                -1_000_000 <= residual <= b - a,
                "negative or out-of-range Bolt residual",
            )
            require(db["op"] == op, "mismatched function")
            sid = parent + ".query" + suffix
            add(
                i,
                "neo4j_query",
                a,
                b,
                sid,
                parent,
                hop=1 if db["op"] == "page" else 3,
                rows_returned=db["size"],
                hit_hub=record["degree"] == 100000,
            )
            if residual < 0:
                # Neither endpoint is known. Keep the measured driver span intact.
                rows.append(
                    dict(
                        run_id=record["run_id"],
                        agent_id=0,
                        turn=i,
                        span_type="bolt_rtt",
                        t_start_ns=None,
                        t_end_ns=None,
                        attrs=json.dumps(
                            dict(derived=True, reason="server_ms_resolution")
                        ),
                        span_id=parent + ".bolt" + suffix,
                        parent_span_id=sid,
                    )
                )
            else:
                add(
                    i,
                    "bolt_rtt",
                    b - residual,
                    b,
                    parent + ".bolt" + suffix,
                    sid,
                    derived=True,
                )
    return rows


def step_cost(rows):
    """One step's wall time and the exclusive time on its last-finishing path."""
    (step,) = [s for s in rows if s["span_type"] == "agent_step"]
    children = [s for s in rows if s["parent_span_id"] == step["span_id"]]

    def elapsed(s):
        return s["t_end_ns"] - s["t_start_ns"]

    wall = elapsed(step)
    require(wall > 0, "empty agent step")
    totals = Counter()
    for s in children:
        if s["span_type"] in TYPES[:3]:
            totals[s["span_type"]] += elapsed(s)
    tools = [s for s in children if s["span_type"] == "tool_call"]
    require(tools and max(t["t_end_ns"] for t in tools) == step["t_end_ns"], "step end")
    (tool,) = [s for s in tools if s["t_end_ns"] == step["t_end_ns"]]
    queries = [s for s in rows if s["parent_span_id"] == tool["span_id"]]
    totals["tool_call"] = elapsed(tool)
    for q in queries:
        (bolt,) = [s for s in rows if s["parent_span_id"] == q["span_id"]]
        totals["tool_call"] -= elapsed(q)
        totals["neo4j_query"] += elapsed(q)
        if bolt["t_end_ns"] is not None:
            totals["neo4j_query"] -= elapsed(bolt)
            totals["bolt_rtt"] += elapsed(bolt)
    require(
        min(totals.values()) >= 0 and sum(totals.values()) <= wall, "step attribution"
    )
    return wall, totals


def dominant(rows):
    """Pool turn wall times. Unattributed gaps remain in the denominator."""
    wall = 0
    totals = Counter()
    groups = {}
    for s in rows:
        groups.setdefault((s["run_id"], s["agent_id"], s["turn"]), []).append(s)
    for stages in groups.values():
        duration, cost = step_cost(stages)
        totals.update(cost)
        wall += duration
    return max(totals, key=lambda k: totals[k] / wall)


def summary(record, rows):
    key = record["run_id"]
    ok = record["status"] == "ok"
    wall = (record["end"] - record["start"]) / 1e6 if ok else None
    out = dict(
        run_id=key,
        status=record["status"],
        **dict(CONFIG, via_hub=record["degree"] == 100000),
        e2e_p50_ms=wall,
        e2e_p99_ms=wall,
    )
    for k in TYPES:
        samples = sorted(
            (s["t_end_ns"] - s["t_start_ns"]) / 1e6
            for s in rows
            if s["span_type"] == k and s["t_end_ns"] is not None
        )
        out[k + "_p50_ms"] = median(samples) if ok and samples else None
        # Nearest rank at p99 is the maximum for this <=4-turn run.
        out[k + "_p99_ms"] = max(samples) if ok and samples else None
    out["dominant_bottleneck"] = dominant(rows) if ok and rows else None
    return out


def activity(rows, end, a, b, offset_ok=True):
    """Return unambiguous full sensor windows and simultaneous activity intersections."""
    field = "sm_active" if any("sm_active" in row for row in rows) else "gpm_sm_util"
    maxgap = 150_000_000 if field == "sm_active" else 300_000_000
    windows = []
    for gpu in range(3):
        seq = [r for r in rows if r["gpu_id"] == gpu]
        partial = []
        for left, right in zip(seq, seq[1:]):
            lo, hi = left["ts_ns"], right["ts_ns"]
            v = right[field]
            if offset_ok and 0 < hi - lo <= maxgap and v is not None:
                partial.append((lo, hi, v))
        windows.append(partial)

    def intersect(inside):
        pieces = []
        points = {0, end}
        for seq in windows:
            for lo, hi, _ in seq:
                points.update([max(0, min(end, lo)), max(0, min(end, hi))])
        points = sorted(points)
        for lo, hi in zip(points, points[1:]):
            values = []
            for seq in windows:
                for x, y, v in seq:
                    if x <= lo and y >= hi and (not inside or (a <= x and y <= b)):
                        values.append(v)
                        break
            if len(values) == 3:
                pieces.append((lo, hi, max(values) <= 0.05))
        return pieces

    def length(pieces):
        return sum(y - x for x, y, _ in pieces)

    def low(pieces):
        return [[x, y] for x, y, idle in pieces if idle]

    alltime = intersect(False)
    inside = intersect(True)
    quiet = low(inside)
    return dict(
        sensor=field,
        stall_ratio=sum(y - x for x, y in low(alltime)) / end
        if end and length(alltime) == end
        else None,
        valid_ms=length(inside) / 1e6,
        low_ms=sum(y - x for x, y in quiet) / 1e6 if inside else None,
        shade=quiet,
    )


def metrics(spans, samples, duration_ns, offset_ok=True):
    ms = dict(queue=0, prefill=0, decode=0, fetch=0, e2e=duration_ns / 1e6)
    turns = []

    def duration(row):
        return (row["t_end_ns"] - row["t_start_ns"]) / 1e6

    parts = [{s["span_type"]: s for s in spans if s["turn"] == i} for i in (1, 2, 3)]
    for i, p in enumerate(parts):
        a = json.loads(p["prefill"]["attrs"])
        vals = {
            label: duration(p[key])
            for label, key in [
                ("queue", "queue_wait"),
                ("prefill", "prefill"),
                ("decode", "decode"),
            ]
        }
        db = (
            sum(
                duration(s)
                for s in spans
                if s["turn"] == i + 1 and s["span_type"] == "neo4j_query"
            )
            if "neo4j_query" in p
            else None
        )
        for k, v in vals.items():
            ms[k] += v
        ms["fetch"] += db or 0
        wait = (
            (parts[i + 1]["prefill"]["t_start_ns"] - p["decode"]["t_end_ns"]) / 1e6
            if i < 2
            else None
        )
        require(wait is None or wait >= 0, "negative tool wait")
        turns.append(
            dict(
                **vals,
                prompt=a["prompt_tokens"],
                cached=a["cached_tokens"],
                new=a["prompt_tokens"] - a["cached_tokens"],
                output=json.loads(p["decode"]["attrs"])["generated_tokens"],
                fetch=db,
                tool_wait_ms=wait,
            )
        )
    for i, t in enumerate(turns):
        t["uncached_input_tokens"] = turns[i + 1]["new"] if i < 2 else None
    ms.update(
        page=turns[0]["fetch"],
        paths=turns[1]["fetch"],
        third=turns[2]["prefill"],
        other=ms["e2e"] - (ms["queue"] + ms["prefill"] + ms["decode"] + ms["fetch"]),
    )
    measures = [
        activity(samples, duration_ns, q["t_start_ns"], q["t_end_ns"], offset_ok)
        for q in spans
        if q["turn"] == 2 and q["span_type"] == "neo4j_query"
    ]
    merged = measures[0].copy()
    if len(measures) > 1:
        merged["shade"] = [p for a in measures for p in a["shade"]]
        merged["valid_ms"] = sum(a["valid_ms"] for a in measures)
        merged["low_ms"] = (
            sum(a["low_ms"] or 0 for a in measures) if merged["valid_ms"] else None
        )
    return dict(ms=ms, turns=turns, activity=merged)
