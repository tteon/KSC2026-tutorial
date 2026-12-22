"""Deterministic synthetic bank and frozen language-model contract."""

import hashlib
import json
from random import Random
from itertools import islice
from pathlib import Path
from summarize import require

ROOT = Path(__file__).resolve().parent
MODEL = "deepseek-v4.1-flash-1214"
LEVELS = (1000, 10000, 100000)

PAGE = """MATCH (:Account {g:$g,id:1})-[p:PAY {g:$g}]->(b:Account {g:$g})
WHERE p.ts >= $lo AND p.ts < $hi
RETURN p.id AS event,b.id AS recipient ORDER BY p.ts,p.id LIMIT $limit"""
K = 1024
COMMON = """MATCH path = (:Account {g:$g,id:1})-[:PAY {g:$g,id:$event}]->
             (:Account {g:$g,id:999})-[:PAY*1..2]->(dst:Account {g:$g})
WITH relationships(path) AS edges, dst
WHERE all(e IN edges WHERE e.g = $g AND e.ts >= $lo AND e.ts < $hi)
  AND all(i IN range(1, size(edges)-1) WHERE edges[i-1].ts < edges[i].ts)
WITH last(edges) AS tail, dst
WITH tail.ts AS arrival, tail.id AS event, dst.id AS recipient
ORDER BY arrival, event LIMIT $k
"""
QUERIES = dict(
    page=PAGE,
    C=COMMON
    + """RETURN count(*) AS examined,
sum(CASE WHEN recipient = $target THEN 1 ELSE 0 END) AS hits""",
    D=COMMON + "RETURN event, recipient ORDER BY arrival, event LIMIT $k",
)
T0 = 1700000000000
HI = T0 + 2000000


def binding(d, b):
    return dict(
        g=f"trace{b}-{d}", lo=T0, hi=HI, limit=17, event=100002, k=K, target=998
    )


def u(i):
    return 300 + i if i < 205 else 10000 + i


def ids(d):
    return [1, 999, 998, *range(100, 164), *range(200, 215), *(u(i) for i in range(d))]


def edges(d, b):
    # Every larger graph has exactly the same first K records.
    others = iter(range(200, 215))
    for j in range(16):
        yield [1, 999 if j == 2 else next(others), T0 + j, 100000 + j]
    yield [1, 999, HI, 100016]
    rnd = Random(21214100)
    dest = []
    for j in range(d):
        pos = 5 * j
        yield [999, u(j), T0 + 100 + pos, 200000 + pos]
        for k in range(1, 5):
            if not dest:
                dest = list(range(100, 164))
                rnd.shuffle(dest)
            v = dest.pop()
            yield [
                u(j),
                998 if pos + k == 8 else v,
                T0 + 100 + pos + k,
                200000 + pos + k,
            ]
    if b == 9:
        for j in range(d):
            for k in range(5):
                if not dest:
                    dest = list(range(100, 164))
                    rnd.shuffle(dest)
                n = d * 5 + j * 5 + k
                yield [u(j), dest.pop(), T0 + 100 + n, 200000 + n]


def sig(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


QUESTION = (
    "Among the first 1024 time-ordered payment paths through account 999, did any reach account 998? "
    "Follow this exact procedure using one tool per turn. First call page with no arguments. "
    "Each page row is [event ID, recipient ID]. Find the event with recipient 999. "
    "Then call trace_payments once using that event ID. The reply is either a summary (hits = number reaching 998) "
    "or rows [event ID, destination ID]. Finally call finish with yes if hits > 0 or destination 998 occurs, otherwise no. Use tools only, no prose."
)


def tool(name, description, props):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=description,
            parameters=dict(
                type="object",
                properties=props,
                required=list(props),
                additionalProperties=False,
            ),
        ),
    )


TOOLS = [
    tool("page", "Read the 16 transfers from the source account.", {}),
    tool(
        "trace_payments",
        "Trace the first 1024 direct and one-intermediary transfers after this payment to account 999.",
        {"event": {"type": "integer"}},
    ),
    tool(
        "finish",
        "Return the final decision.",
        {"answer": {"type": "string", "enum": ["yes", "no"]}},
    ),
]


WINDOW = """MATCH (:Account {g:$g,id:1})-[p:PAY {g:$g,id:$event}]->(h:Account {g:$g,id:999})
WHERE p.ts >= $lo AND p.ts < $hi
MATCH (h)-[q:PAY]->(u:Account)
WHERE q.g=$g AND q.ts > p.ts AND q.ts < $cut
CALL (u,q) {
  RETURN q AS tail, u AS dst
  UNION ALL
  MATCH (u)-[r:PAY]->(v:Account)
  WHERE r.g=$g AND r.ts > q.ts AND r.ts < $cut
  RETURN r AS tail, v AS dst
}
WITH tail,dst WHERE dst.g=$g
WITH tail.ts AS arrival, tail.id AS event, dst.id AS recipient
ORDER BY arrival, event LIMIT $k
"""
MATERIAL = """MATCH (s:OrderedPaths {g:$g,anchor:$event})
WHERE s.lo=$lo AND s.hi=$hi AND s.k=$k
"""
WRITE = """CREATE (:OrderedPaths {g:$g, anchor:$event,lo:$lo,hi:$hi,k:$k,events:$ids,targets:$addresses})"""
SQL = dict(
    base={k: QUERIES[k] for k in "CD"},
    window={k: WINDOW + QUERIES[k][len(COMMON) :] for k in "CD"},
    saved=dict(
        C=MATERIAL
        + """RETURN size(s.events) AS examined, size([v IN s.targets WHERE v=$target]) AS hits""",
        D=MATERIAL
        + """WITH s.events AS ids, s.targets AS targets
UNWIND range(0,size(ids)-1) AS i
RETURN ids[i] AS event,targets[i] AS recipient ORDER BY i""",
    ),
)


def spec(d, v, k, source=None):
    p = binding(d, 4)
    stmt = QUERIES[k]
    if source is not None:
        require(v == "base" and source in range(1, 5), "source")
        stmt = stmt.replace("id:1}", "id:$source}")
        require("id:$source}" in stmt, "bound sender")
        p.update(source=source, event=100002 + (source - 1) * 10000)
    elif v == "fallback" and k != "page":
        stmt = WINDOW + stmt[len(COMMON) :]
    elif v == "window" and k != "page":
        stmt = SQL["window"][k]
        p["cut"] = min(p["hi"], p["lo"] + 2048)
    elif v == "saved" and k != "page":
        stmt = SQL["saved"][k]
    return stmt, p


def question(source):
    return (f"{source} is the source account. " if source else "") + QUESTION


def source_edges(d, source):
    require(1 <= source <= 4, "source account")
    rows = list(islice(edges(d, 4), 17))
    for edge in rows:
        edge[0] = source
        edge[3] += (source - 1) * 10000
    return rows


def prompt_page(d, source):
    return [[event, dst] for _, dst, ts, event in source_edges(d, source) if ts < HI]


def oracle(d, width=HI - T0):
    """Independent ordered graph traversal, no DB, no timing assumptions."""
    arcs = iter(edges(d, 4))
    step = {}
    out = []
    for src, dst, when, event in arcs:
        if when >= min(T0 + width, HI):
            continue
        if src == 999 and when > T0 + 2:
            step[dst] = when
        elif src not in step or when <= step[src]:
            continue
        out.append((when, event, dst))
        if len(out) == K:
            break  # edges() emits the hub tails in increasing timestamp order
    return [[e, v] for _, e, v in sorted(out)]


def decision(values):
    return [[len(values), sum(v == 998 for _, v in values)]]


def sticky(agent):
    identity = f"conversation-{agent}"
    return int(hashlib.sha256(identity.encode()).hexdigest(), 16) % 3


def jobs():
    return json.loads(
        (ROOT / "reference" / "schedule.json").read_text(encoding="utf-8")
    )
