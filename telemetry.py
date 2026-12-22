"""Optional vLLM worker counters, 250 ms polling and 1 s Bolt probe."""

import asyncio
from collections import Counter
import math
import re
from time import monotonic_ns as clock
from neo4j import READ_ACCESS, Query
from summarize import require

ACTIVE = "num_requests_running"
WAIT = "num_requests_waiting"
USAGE = "kv_cache_usage_perc"
HITS = "prefix_cache_hits_total"
DENOM = "prefix_cache_queries_total"
PREEMPT = "num_preemptions_total"
DONE = "request_success_total"
SERIES = (ACTIVE, WAIT, USAGE, HITS, DENOM, PREEMPT)


def parse(body):
    values = [Counter() for _ in range(3)]
    for line in body.splitlines():
        if not line.startswith("vllm:"):
            continue
        key = line[5:].split("{", 1)[0]
        if key not in (*SERIES, DONE, "cache_config_info"):
            continue
        match = re.search(r'[{,]engine="(\d+)"', line)
        if match:
            r = values[int(match[1])]
            if key == "cache_config_info":
                require(
                    re.search(r'[{,]enable_prefix_caching="(true|1)"', line, re.I),
                    "APC",
                )
                r[key] = 1
            else:
                v = float(line.rsplit("}", 1)[1].split()[0])
                require(
                    math.isfinite(v) and v >= 0 and (key == USAGE or v.is_integer()),
                    "metric type",
                )
                r[key] += v
    for rank in values:
        require(
            set((*SERIES, "cache_config_info")) <= rank.keys() and rank[USAGE] <= 1,
            "metric availability",
        )
    return values


async def snapshot(client, idle=False):
    response = await client.get("/metrics", timeout=5)
    end = clock()
    response.raise_for_status()
    ranks = parse(response.text)
    totals = sum(ranks, Counter())
    if idle:
        require(not (totals[ACTIVE] or totals[WAIT]), "engine busy")
    return end, ranks, totals


def sample(prev, curr, ts):
    hits, queries, preempt = (int(curr[k] - prev[k]) for k in (HITS, DENOM, PREEMPT))
    require(0 <= hits <= queries and preempt >= 0, "counter delta")
    return dict(
        run_id="on",
        ts_ns=ts,
        num_running=int(curr[ACTIVE]),
        num_waiting=int(curr[WAIT]),
        kv_cache_usage=curr[USAGE] / 3,
        prefix_cache_hit_rate=hits / queries if queries else None,
        preemptions=preempt,
    )


async def periodic(record, stopped, period, measure):
    tick = record["start"]
    while not stopped.is_set():
        delay = (tick - clock()) / 1e9
        if delay > 0:
            try:
                await asyncio.wait_for(stopped.wait(), delay)
                return
            except TimeoutError:
                pass
        if not stopped.is_set():
            await measure()
        tick += period
        if tick < clock():
            tick += ((clock() - tick) // period + 1) * period


async def monitor(record, stopped, client, driver, prev):
    async def poll():
        nonlocal prev
        stamp, _, curr = await snapshot(client)
        if not stopped.is_set():
            record["metrics"].append(
                dict(
                    sample(prev, curr, stamp - record["start"]), run_id=record["run_id"]
                )
            )
            prev = curr

    async def probe():
        async with driver.session(
            database="neo4j", default_access_mode=READ_ACCESS
        ) as s:
            statement = Query("RETURN 1", timeout=4)
            start = clock()
            result = await s.run(statement)
            value = await result.values()
            await result.consume()
            end = clock()
            require(value == [[1]], "probe response")
            if not stopped.is_set():
                record["probe"].append(
                    dict(
                        run_id=record["run_id"],
                        ts_ns=end - record["start"],
                        rtt_ns=end - start,
                    )
                )

    async with asyncio.TaskGroup() as group:
        group.create_task(periodic(record, stopped, 250_000_000, poll))
        group.create_task(periodic(record, stopped, 1_000_000_000, probe))


async def counters(client):
    r = await client.get("/metrics", timeout=6)
    r.raise_for_status()
    ranks = parse(r.text)
    require(all(x[ACTIVE] == x[WAIT] == 0 for x in ranks), "other live requests")
    for line in r.text.splitlines():
        m = re.match(
            r'vllm:(iteration_tokens_total_(?:count|sum)|generation_tokens_total)\{[^}]*engine="([012])"[^}]*\}\s+(\S+)',
            line,
        )
        if m:
            ranks[int(m[2])][m[1]] = int(float(m[3]))
    require(
        all(
            {
                "iteration_tokens_total_count",
                "iteration_tokens_total_sum",
                "generation_tokens_total",
                DONE,
            }
            <= set(r)
            for r in ranks
        ),
        "rank counters",
    )
    return ranks


def batch_delta(before, after):
    return [
        {
            key: int(b[key] - a[key])
            for key in [
                DONE,
                "iteration_tokens_total_count",
                "iteration_tokens_total_sum",
                "generation_tokens_total",
            ]
        }
        for a, b in zip(before, after, strict=True)
    ]
