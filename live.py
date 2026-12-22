"""New measurements use a new output directory and never overwrite the reference."""

import asyncio
import itertools
import json
import os
import secrets
from collections import Counter, defaultdict
from time import monotonic_ns as clock
from statistics import median
import httpx
from agent import Chat, play
from protocol import sticky, jobs, LEVELS, MODEL
from replay import frames, collect, distribution, write_stats
from summarize import activity, metrics, require, summary
from telemetry import counters, monitor, batch_delta, DONE
from db import connect, native_db, docker_db, prepare


def log(path, obj):
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=f)


def messages(r, chat):
    def item(key, role, value, n=None):
        return dict(
            span_id=r["id"] + "/" + key, role=role, content=value, content_tokens=n
        )

    yield item("t1.prefill", "user", r["question"])
    for idx, fn in enumerate(chat.functions):
        n = r["calls"][idx].get("generated") if r["calls"] else None
        yield item(
            f"t{idx + 1}.decode",
            "model",
            dict(tool_calls=[dict(type="function", function=fn)]),
            n,
        )
        if idx < len(chat.tools):
            op, k, stmt, p, value = chat.tools[idx]
            sid = f"t{idx + 1}.{op}"
            yield item(sid, "harness", dict(template_id=k, cypher=stmt, parameters=p))
            if k == "D":
                value = dict(
                    preview=json.loads(value)["rows"][:20],
                    full_bytes=len(value.encode()),
                )
            yield item(sid + ".query", "tool", value)


def finalize(r, origin):
    r["end"] -= origin
    r["sent"] -= origin
    for t in r["calls"] + r["tools"] + [q for t in r["tools"] for q in t["queries"]]:
        for k in ("start", "end", "stop", "first", "last"):
            if k in t:
                t[k] -= origin
    for k in ("query_begin", "statement", "db_inflight"):
        r.pop(k, None)


async def round_run(job, args, db, probe, client, sampler, sensor, tables):
    rid = job["round_id"]
    ref = args.engine == "reference"
    if ref:
        before = await counters(client)
        result = await client.post("/reset_prefix_cache?reset_external=true")
        result.raise_for_status()
        require(result.json()["success"] is True, "cache reset")
        start = await counters(client)
        require([v[DONE] for v in before] == [v[DONE] for v in start], "other requests")
    order = itertools.count()
    salt = secrets.token_hex(16)
    ready = asyncio.Event()

    async def agent(idx):
        def route():
            if job["routing"] == "per_request":
                return next(order) % 3
            return sticky(idx) if job["routing"] == "sticky" else 0

        a = dict(
            id=f"{rid}-a{idx}",
            agent=idx,
            a=idx,
            degree=job["d"],
            varied=job["phase"] == "V",
            calls=[],
            tools=[],
            fingerprints=[],
            error=None,
        )
        chat = Chat(client, a, args)
        await ready.wait()
        if job["start_mode"] == "stagger" and idx:
            await asyncio.sleep(max(0, 0.5 * idx - (clock() - origin) / 1e9))
        a["sent"] = clock()
        try:
            async with asyncio.timeout(75):
                await play(a, db, chat, job["k"], job["query_variant"], route, salt)
        except Exception as exc:
            a["error"] = dict(
                stage="neo4j" if a.get("db_inflight") else "client",
                kind=type(exc).__name__,
            )
        a["end"] = clock()
        return a, chat

    tasks = [asyncio.create_task(agent(i)) for i in range(job["concurrency"])]
    stop = asyncio.Event()
    await asyncio.sleep(0)
    origin = clock()
    trace = dict(run_id=rid, start=origin, metrics=[], probe=[])
    if ref:
        task = asyncio.create_task(
            monitor(trace, stop, sampler, probe, sum(start, Counter()))
        )
    ready.set()
    pairs = await asyncio.gather(*tasks)
    trace["end"] = clock()
    stop.set()
    wall = trace["end"] - origin
    for a, chat in pairs:
        finalize(a, origin)
        for row in messages(a, chat):
            log(args.out / "messages.jsonl", row)
    gpu = []
    delta = []
    if ref:
        await task
        delta = batch_delta(start, await counters(client))
        if sensor:
            await asyncio.sleep(0.165)
            gpu = sensor.extract(trace)
    record = dict(
        job=job,
        agents=[a for a, _ in pairs],
        round_ns=wall,
        metrics=trace["metrics"],
        probe=trace["probe"],
        gpu=gpu,
        delta=delta,
    )
    ratio = activity(gpu, wall, 0, wall)["stall_ratio"] if gpu else None
    trial = dict(
        agents=[],
        wall=wall / 1e6,
        delta=delta,
        share=ratio,
        low=None if ratio is None else ratio * wall / 1e6,
    )
    for a, _ in pairs:
        if ref:
            spans = []
            if not a["error"]:
                try:
                    run, spans = frames(job, a)
                except (ValueError, KeyError, TypeError) as exc:
                    a["error"] = dict(stage="timing", kind=type(exc).__name__)
            if a["error"]:
                run = summary(
                    dict(run_id=a["id"], status="failed", degree=job["d"]), []
                )
                run.update(
                    {
                        k: job[k]
                        for k in (
                            "round_id",
                            "concurrency",
                            "start_mode",
                            "routing",
                            "query_variant",
                        )
                    }
                )
            collect(tables, run, spans, record)
            if spans:
                m = metrics(spans, gpu, wall)
                m["ms"]["e2e"] = run["e2e_p50_ms"]
                m["ms"]["other"] -= wall / 1e6 - run["e2e_p50_ms"]
                trial["agents"].append(dict(**m, error=None, status="ok"))
            else:
                trial["agents"].append(dict(status="failed", error=a["error"]))
        a["status"] = "failed" if a["error"] else "ok"
        if not a["error"]:
            a["elapsed_ms"] = (a["end"] - a["sent"]) / 1e6
            a["fetch_ms"] = (
                sum(q["stop"] - q["start"] for q in a["tools"][1]["queries"]) / 1e6
            )
    log(args.out / "rounds.jsonl", record)
    if ref:
        sent = [
            sum(c["rank"] == i for a, _ in pairs for c in a["calls"]) for i in range(3)
        ]
        require(
            sent == [d[DONE] for d in delta],
            "counter mismatch or another client. Stop.",
        )
    print(rid, [a["status"] for a, _ in pairs], flush=True)
    return trial, record


async def session(uri, args, levels, plan):
    async with connect(uri) as db:
        await prepare(db, levels, args.campaign == "revision", args.out)
        if args.command == "graph":
            return 0
        tables = defaultdict(list)
        groups = defaultdict(list)
        simple = defaultdict(list)
        opts = dict(base_url=args.endpoint, timeout=45, trust_env=False)
        if args.engine != "scripted" and os.environ.get("MODEL_API_KEY"):
            opts["headers"] = {"Authorization": "Bearer " + os.environ["MODEL_API_KEY"]}
        sensor = None
        failures = 0
        async with (
            connect(uri) as probe,
            httpx.AsyncClient(**opts) as client,
            httpx.AsyncClient(**opts) as sampler,
        ):
            if args.engine == "reference":
                model = (await client.get("/v1/models")).json()["data"]
                require([m["id"] for m in model] == [MODEL], "model preflight")
                await counters(client)
                await probe.verify_connectivity()
            try:
                if args.dcgm:
                    from gpu import Sensor, observe

                    sensor = Sensor()
                    require(observe(sensor)["pass"], "DCGM samples")
                for job in plan:
                    trial, record = await round_run(
                        job, args, db, probe, client, sampler, sensor, tables
                    )
                    failures += sum(a["status"] != "ok" for a in record["agents"])
                    if job["rep"]:
                        groups[job["cell"]].append(trial)
                        simple[job["cell"]].extend(record["agents"])
            finally:
                if sensor:
                    sensor.close()
                    proof = sensor.inspect()
                    log(args.out / "sensor.json", proof)
                    require(
                        not proof["error"] and proof["offset_drift_ns"] < 1000000,
                        "invalid DCGM capture",
                    )
        if args.engine == "reference":
            write_stats(args.out, {k: distribution(g) for k, g in groups.items()})
            if args.parquet:
                from columnar import write

                write(args.out, tables)
        else:
            result = {}
            for k, agents in simple.items():
                good = [a for a in agents if not a["error"]]
                result[k] = dict(
                    engine=args.engine,
                    n=len(agents),
                    ok=len(good),
                    failed=len(agents) - len(good),
                    **{
                        key: median(a[key] for a in good) if good else None
                        for key in ("elapsed_ms", "fetch_ms")
                    },
                )
            log(args.out / "summary.json", result)
            print(result)
        return int(failures > 0)


def run(args):
    campaign = [
        j for j in jobs() if (j["phase"] in "VF") == (args.campaign == "revision")
    ]
    plan = []
    levels = LEVELS if args.all_degrees else [1000]
    if args.command == "run":
        if args.engine == "reference":
            require(
                args.exclusive and args.model == MODEL,
                "reference requires --exclusive and the 1214 model alias",
            )
        else:
            require(
                not (args.dcgm or args.parquet or args.exclusive or args.full),
                "use reference mode for DP3 and instrumentation",
            )
        if args.parquet:
            import columnar  # noqa: F401
        plan = (
            campaign if args.full else [j for j in campaign if j["cell"] == args.cell]
        )
        require(plan, "choose a matching cell from python lab.py plan")
        if args.engine != "reference":
            require(
                all(j["concurrency"] == 1 for j in plan),
                "portable mode is single-client",
            )
        levels = LEVELS if args.full else [plan[0]["d"]]
    args.out.mkdir(parents=True, exist_ok=False)
    log(
        args.out / "manifest.json",
        dict(
            command=args.command,
            campaign=args.campaign,
            engine=getattr(args, "engine", None),
            model=args.model
            if args.command == "run" and args.engine != "scripted"
            else None,
            levels=levels,
            plan=plan,
            dcgm=getattr(args, "dcgm", False),
        ),
    )
    with docker_db() if args.docker else native_db() as uri:
        return asyncio.run(session(uri, args, levels, plan))
