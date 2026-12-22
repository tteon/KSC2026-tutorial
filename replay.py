"""Rebuild the 33 Phase 3 conditions from relative event boundaries, offline."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from statistics import median
from protocol import ROOT, LEVELS, SQL, decision, jobs, oracle, sig, sticky
from summarize import TYPES, activity, materialize, metrics, require, summary


def med(values):
    xs = [v for v in values if v is not None]
    return median(xs) if xs else None


def batch(rs):
    out = []
    for i in range(3):
        counts = Counter()
        for r in rs:
            counts.update(r["delta"][i])
        steps = counts["iteration_tokens_total_count"]
        out.append(
            dict(
                requests=counts["request_success_total"],
                steps=steps,
                tokens=counts["iteration_tokens_total_sum"] / steps if steps else None,
                outputs=counts["generation_tokens_total"] / steps if steps else None,
            )
        )
    return out


def distribution(rs):
    people = [a for r in rs for a in r["agents"]]
    valid = [a for a in people if a["status"] == "ok"]

    def series(k):
        return [a["ms"][k] for a in valid]

    def turn(k, i):
        return med(a["turns"][i][k] for a in valid)

    err = [a for a in people if a["error"]]
    return dict(
        n=len(people),
        ok=len(valid),
        failed=len(err),
        db_fail=sum(a["error"]["stage"] == "neo4j" for a in err),
        e2e=med(series("e2e")),
        fetch=med(series("paths")),
        wait=turn("tool_wait_ms", 1),
        round=med(r["wall"] for r in rs),
        low=med(r["low"] for r in rs),
        share=med(r["share"] for r in rs),
        shade=med(a["activity"]["low_ms"] for a in valid),
        window_n=sum(a["activity"]["low_ms"] is not None for a in valid),
        turns=[
            {k: turn(k, i) for k in ["cached", "new", "prefill", "prompt"]}
            for i in range(3)
        ],
        batch=batch(rs),
        prefill=med(series("prefill")),
        cached=med(sum(t["cached"] for t in a["turns"]) for a in valid),
        uncached=med(sum(t["new"] for t in a["turns"]) for a in valid),
        third=med(series("third")),
    )


def frames(job, a):
    """Validate and place engine durations on the common monotonic clock."""
    rid = a["id"]
    require(
        len(a["calls"]) == 3
        and [t["op"] for t in a["tools"]] == ["page", "trace_payments", "finish"],
        "tool path",
    )
    rec = dict(
        run_id=rid,
        degree=job["d"],
        start=0,
        end=a["end"],
        calls=a["calls"],
        tools=a["tools"],
    )
    rows = materialize(rec)
    for s in rows:
        s["agent_id"] = a["agent"]
        for k in ("span_id", "parent_span_id"):
            if s[k] is not None:
                s[k] = rid + "/" + s[k]
        if s["span_type"] in TYPES[:3]:
            attrs = json.loads(s["attrs"])
            attrs["dp_rank"] = a["calls"][s["turn"] - 1]["rank"]
            s["attrs"] = json.dumps(attrs)
    run = summary(dict(rec, status="ok", start=a["sent"]), rows)
    for k in ("concurrency", "start_mode", "routing", "query_variant", "round_id"):
        run[k] = job[k]
    return run, rows


def collect(tables, run, spans, round_data):
    tables["runs"].append(run)
    tables["spans"].extend(spans)
    for target, source in [
        ("gpu_metrics", "gpu"),
        ("vllm_metrics", "metrics"),
        ("bolt_probe", "probe"),
    ]:
        tables[target].extend(dict(p, run_id=run["run_id"]) for p in round_data[source])


def check_hashes():
    for line in (ROOT / "reference/SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ")
        require(
            hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest,
            "file changed: " + path,
        )


def check_graph(sweep):
    require(SQL == sweep["sql"], "template mismatch")
    for d in LEVELS:
        data = oracle(d)
        require(len(data) == 1024 and decision(data) == [[1024, 1]], "seed")
        for check in sweep["followup"]["checks"]:
            if check["d"] != d:
                continue
            widths = [check["width"] * 2**i for i in range(check["queries"])]
            require([len(oracle(d, w)) for w in widths] == check["counts"], "window")
            require(
                sig(data if check["k"] == "D" else decision(data))
                == check["ordered_signature"],
                "ordering",
            )


def write_stats(out, cells):
    (out / "summary.json").write_text(
        json.dumps(cells, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "condition",
                "n",
                "ok",
                "failed",
                "e2e_ms",
                "t2_fetch_ms",
                "tool_wait_ms",
                "cached_tokens",
                "uncached_tokens",
                "prefill_ms",
                "round_ms",
                "low_ms",
            ]
        )
        for cell, v in cells.items():
            writer.writerow(
                [cell]
                + [
                    v[k]
                    for k in (
                        "n",
                        "ok",
                        "failed",
                        "e2e",
                        "fetch",
                        "wait",
                        "cached",
                        "uncached",
                        "prefill",
                        "round",
                        "low",
                    )
                ]
            )


def replay(out, parquet=False):
    check_hashes()
    sweep = json.loads((ROOT / "data.json").read_text(encoding="utf-8"))["sweep"]
    check_graph(sweep)
    trials = {t["round_id"]: t for t in sweep["rounds"]}
    groups = defaultdict(list)
    tables = defaultdict(list)
    warm = unknown = 0
    with (ROOT / "reference/timing.jsonl").open(encoding="utf-8") as stream:
        for j, line in zip(jobs(), stream, strict=True):
            receipt = json.loads(line)
            rid = j["round_id"]
            require(
                receipt["round_id"] == rid
                and len(receipt["agents"]) == j["concurrency"],
                rid,
            )
            measured = j["rep"] != 0
            obs = trials.pop(rid) if measured else receipt
            wall = receipt["round_ns"]
            gpu = obs["gpu"]
            ratio = activity(gpu, wall, 0, wall)["stall_ratio"]
            trial = dict(
                delta=receipt["delta"],
                agents=[],
                wall=wall / 1e6,
                share=ratio,
                low=ratio * wall / 1e6 if ratio is not None else None,
            )
            ranks = sorted(
                (c["start"], c["rank"]) for a in receipt["agents"] for c in a["calls"]
            )
            if j["routing"] == "per_request":
                require(
                    all(rank == i % 3 for i, (_, rank) in enumerate(ranks)),
                    "rank sequence",
                )
            for a in receipt["agents"]:
                idx = a["agent"]
                require(
                    a["id"] == f"{rid}-a{idx}" and 0 <= a["sent"] < a["end"] <= wall,
                    "round bounds",
                )
                if j["routing"] != "per_request":
                    rank = sticky(idx) if j["routing"] == "sticky" else 0
                    require(all(c["rank"] == rank for c in a["calls"]), "routing")
                run, spans = frames(j, a)
                unknown += sum(x["t_start_ns"] is None for x in spans)
                collect(tables, run, spans, obs)
                if not measured:
                    warm += 1
                    continue
                expected = obs["agents"][idx]
                require(
                    expected["spans"] == spans and expected["id"] == a["id"],
                    "span mismatch " + a["id"],
                )
                m = metrics(spans, gpu, wall)
                m["ms"]["other"] -= wall / 1e6 - run["e2e_p50_ms"]
                m["ms"]["e2e"] = run["e2e_p50_ms"]
                require(
                    m["ms"] == expected["ms"] and m["turns"] == expected["turns"],
                    "timings",
                )
                trial["agents"].append(dict(**m, status="ok", error=None))
            if measured:
                groups[j["cell"]].append(trial)
    cells = {name: distribution(ts) for name, ts in groups.items()}
    require(not trials and cells == sweep["cells"], "metrics differ from reference")
    require(
        len(cells) == 33
        and len(tables["runs"]) == 412
        and warm == 103
        and unknown == 7,
        "coverage",
    )
    out.mkdir(parents=True, exist_ok=True)
    write_stats(out, cells)
    if parquet:
        from columnar import write

        write(out, tables)
    print("PASS | 33 conditions | 309 measured + 103 warm-ups | 7 null Bolt intervals")
    print("All per-turn timings and cell summaries match. Output:", out)
    return cells
