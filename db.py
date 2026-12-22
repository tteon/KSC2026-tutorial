"""Only operate on a disposable, loopback-bound Neo4j created for this invocation."""

import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from time import monotonic_ns as clock
from neo4j import AsyncGraphDatabase, Query
from neo4j.exceptions import ServiceUnavailable
from protocol import (
    edges,
    ids,
    spec,
    source_edges,
    binding,
    oracle,
    prompt_page,
    decision,
    WRITE,
    sig,
)
from summarize import require

VERSION = "5.26.32"


def connect(uri):
    return AsyncGraphDatabase.driver(
        uri,
        auth=None,
        max_connection_pool_size=4,
        max_transaction_retry_time=0,
        connection_timeout=5,
    )


@contextmanager
def docker_db():
    name = subprocess.check_output(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "-p",
            "127.0.0.1::7687",
            "-e",
            "NEO4J_AUTH=none",
            "-e",
            "NEO4J_server_memory_heap_initial__size=256m",
            "-e",
            "NEO4J_server_memory_heap_max__size=512m",
            "-e",
            "NEO4J_server_memory_pagecache_size=64m",
            "-e",
            "NEO4J_dbms_usage__report_enabled=false",
            "neo4j:" + VERSION + "-community",
        ],
        text=True,
    ).strip()
    try:
        mapping = subprocess.check_output(
            ["docker", "port", name, "7687/tcp"], text=True
        ).strip()
        require(mapping.startswith("127.0.0.1:"), "unexpected Docker bind")
        yield "bolt://" + mapping
    finally:
        subprocess.run(["docker", "stop", name], check=True, stdout=subprocess.DEVNULL)


@contextmanager
def native_db():
    if (
        os.name != "posix"
        or not os.environ.get("NEO4J_HOME")
        or not os.environ.get("JAVA_HOME")
    ):
        raise RuntimeError(
            "Set NEO4J_HOME and JAVA_HOME on macOS/Linux, or use --docker"
        )
    dist = Path(os.environ["NEO4J_HOME"]).resolve()
    java = Path(os.environ["JAVA_HOME"]).resolve()
    with tempfile.TemporaryDirectory(prefix="graphcot-") as temp:
        root = Path(temp)
        for folder in ("bin", "lib"):
            shutil.copytree(dist / folder, root / folder)
        for folder in (
            "data",
            "run",
            "logs",
            "import",
            "conf",
            "plugins",
            "certificates",
        ):
            (root / folder).mkdir()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        config = f"""server.default_listen_address=127.0.0.1
server.bolt.listen_address=127.0.0.1:{port}
server.http.enabled=false
server.https.enabled=false
dbms.security.auth_enabled=false
server.memory.heap.initial_size=256m
server.memory.heap.max_size=512m
server.memory.pagecache.size=64m
dbms.usage_report.enabled=false
"""
        (root / "conf/neo4j.conf").write_text(config, encoding="utf-8")
        env = dict(
            HOME=temp,
            NEO4J_HOME=temp,
            NEO4J_CONF=str(root / "conf"),
            PATH=os.environ["PATH"],
            JAVA_HOME=str(java),
            JAVA_TOOL_OPTIONS=f'"-Djava.io.tmpdir={temp}" "-Djna.tmpdir={temp}" "-Duser.home={temp}" --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED',
        )
        logfile = root / "startup.log"
        with logfile.open("w") as log:
            proc = subprocess.Popen(
                [root / "bin/neo4j", "console"],
                cwd=temp,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                for _ in range(450):
                    text = logfile.read_text(errors="replace")
                    if proc.poll() is not None:
                        raise RuntimeError("Neo4j startup failed\n" + text[-1800:])
                    if "Started." in text:
                        break
                    time.sleep(0.2)
                else:
                    raise TimeoutError("Neo4j startup timed out")
                yield f"bolt://127.0.0.1:{port}"
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                        raise RuntimeError("Neo4j did not stop cleanly")


async def load_graph(s, d, b):
    import itertools

    p = binding(d, b)

    async def write(query, **extra):
        res = await s.run(Query(query, timeout=45), g=p["g"], **extra)
        return await res.consume()

    nodes = ids(d)
    for j in range(0, len(nodes), 5000):
        result = await write(
            "UNWIND $a AS i CREATE (:Account {g:$g,id:i})", a=nodes[j : j + 5000]
        )
        require(result.counters.nodes_created == len(nodes[j : j + 5000]), "nodes")
    it = edges(d, b)
    count = 0
    while chunk := list(itertools.islice(it, 5000)):
        result = await write(
            """UNWIND $a AS e
        MATCH (x:Account {g:$g,id:e[0]}),(y:Account {g:$g,id:e[1]})
        CREATE (x)-[:PAY {g:$g,ts:e[2],id:e[3]}]->(y)""",
            a=chunk,
        )
        require(result.counters.relationships_created == len(chunk), "edges")
        count += len(chunk)
    require(count == d * (b + 1) + 17, "count")
    print("graph", p["g"], len(nodes), count, flush=True)
    return dict(d=d, b=b, nodes=len(nodes), pay=count)


async def read_tool(session, task, stmt, params, k, window=None, record=None):
    """Widen a half-open time interval and replace its result, never append its prefix."""
    attempts = []
    while True:
        bound = dict(params)
        if window is not None:
            require(k in "CD" and window > 0, "window")
            bound["cut"] = min(params["hi"], params["lo"] + window)
        if record is not None:
            record["statement"] = (task["op"], k, stmt, bound)
        q = Query(stmt, timeout=4)
        start = clock()
        if record is not None:
            record["query_begin"] = start
        response = await session.run(q, bound)
        data = await response.values()
        sm = await response.consume()
        stop = clock()
        task["queries"].append(
            dict(
                op=task["op"],
                start=start,
                stop=stop,
                server_available_ms=sm.result_available_after,
                server_consumed_ms=sm.result_consumed_after,
                size=len(data),
            )
        )
        n = data[0][0] if k == "C" else len(data)
        attempts.append(dict(parameters=bound, candidates=n))
        if window is None or n >= params["k"] or bound["cut"] == params["hi"]:
            return data, attempts, sm
        window *= 2


def operators(op):
    yield dict(
        operator=op.get("operatorType", "").split("@")[0],
        rows=op.get("rows"),
        hits=op.get("dbHits"),
    )
    for child in op.get("children", []):
        yield from operators(child)


async def prepare(driver, levels, revision, out):
    evidence = []
    async with driver.session(database="neo4j") as s:
        for _ in range(90):
            try:
                await driver.verify_connectivity()
                break
            except (OSError, ServiceUnavailable):
                await asyncio.sleep(1)
        require(
            await (
                await s.run("CALL dbms.components() YIELD versions RETURN versions[0]")
            ).values()
            == [[VERSION]],
            "wrong Neo4j",
        )
        require(
            not await (await s.run("MATCH (n) RETURN n LIMIT 1")).values(),
            "expected empty DB",
        )
        await (
            await s.run(
                "CREATE CONSTRAINT unique_pair FOR (a:Account) REQUIRE (a.g,a.id) IS UNIQUE"
            )
        ).consume()
        await (await s.run("CALL db.awaitIndexes(30)")).consume()
        for d in levels:
            await load_graph(s, d, 4)
            if revision and d != 10000:
                for src in (2, 3, 4):
                    new = await s.run(
                        """CREATE (a:Account {g:$g,id:$src})
                    WITH a UNWIND $entries AS e
                    MATCH (b:Account {g:$g,id:e[1]})
                    CREATE (a)-[:PAY {g:$g,ts:e[2],id:e[3]}]->(b)""",
                        g=binding(d, 4)["g"],
                        src=src,
                        entries=source_edges(d, src),
                    )
                    require(
                        (await new.consume()).counters.relationships_created == 17,
                        "sender",
                    )
        if not revision:
            costs = {}
            start = clock()
            await (
                await s.run(
                    "CREATE CONSTRAINT path_key FOR (z:OrderedPaths) REQUIRE (z.g,z.anchor) IS UNIQUE"
                )
            ).consume()
            await (await s.run("CALL db.awaitIndexes(30)")).consume()
            ddl = (clock() - start) / 1e6
            for d in levels:
                key = binding(d, 4)
                st = clock()
                stmt, _ = spec(d, "base", "D")
                data = await (await s.run(Query(stmt, timeout=4), key)).values()
                mid = clock()
                result = await s.run(
                    Query(WRITE, timeout=4),
                    key,
                    ids=[e for e, _ in data],
                    addresses=[addr for _, addr in data],
                )
                require((await result.consume()).counters.nodes_created == 1, "saved")
                end = clock()
                costs[d] = dict(
                    read_ms=(mid - st) / 1e6,
                    store_ms=(end - mid) / 1e6,
                    total_ms=(end - st) / 1e6,
                )
            (out / "precompute.json").write_text(
                json.dumps(dict(degrees=costs, shared_ddl_ms=ddl), indent=2)
            )
        for d in levels:
            ref = oracle(d)
            for src in [1, 2, 3, 4] if revision and d != 10000 else [None]:
                for k, expected in (
                    ("page", prompt_page(d, src or 1)),
                    ("C", decision(ref)),
                ):
                    stmt, p = spec(d, "base", k, src)
                    require(
                        await (await s.run(Query(stmt, timeout=4), p)).values()
                        == expected,
                        "source or event",
                    )
            for k in "CD":
                expected = decision(ref) if k == "C" else ref
                variants = [("base", None)]
                variants.extend(
                    [("fallback", 2048), ("fallback", 512)]
                    if revision
                    else [("window", None), ("saved", None)]
                )
                for v, width in variants:
                    stmt, p = spec(d, v, k)
                    task = dict(op="trace_payments", queries=[])
                    rows, hist, _ = await read_tool(s, task, stmt, p, k, width)
                    counts = [x["candidates"] for x in hist]
                    require(
                        rows == expected
                        and counts == ([412, 924, 1024] if width == 512 else [1024]),
                        f"mismatch {d} {v} {k}",
                    )
                    evidence.append(
                        dict(
                            degree=d,
                            variant=v,
                            kind=k,
                            width=width,
                            counts=counts,
                            query_intervals=task["queries"],
                            ordered_signature=sig(rows),
                        )
                    )
            print(f"PASS | degree {d:,} | ordered 1,024 pairs + summary", flush=True)
        (out / "checks.json").write_text(json.dumps(evidence, indent=2))
        if not revision:
            profiles = []
            for d in levels:
                for v in ("base", "window", "saved"):
                    for k in "CD":
                        stmt, params = spec(d, v, k)
                        q = await s.run(Query("PROFILE " + stmt, timeout=4), params)
                        await q.values()
                        ops = list(operators((await q.consume()).profile))
                        profiles.append(
                            dict(
                                d=d,
                                variant=v,
                                k=k,
                                operators=ops,
                                hits=sum(x["hits"] for x in ops),
                            )
                        )
            (out / "profiles.json").write_text(json.dumps(profiles, indent=2))
