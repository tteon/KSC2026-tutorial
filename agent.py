"""Tool calls are selected by a streaming model, or by an explicit offline control."""

import json
from time import monotonic_ns as clock
from neo4j import READ_ACCESS
from db import read_tool
from protocol import K, TOOLS, question, spec, sig
from summarize import require


def merge(parts, delta):
    for tool in delta.get("tool_calls") or ():
        idx = tool["index"]
        item = parts.setdefault(
            idx, dict(id="", type="function", function=dict(name="", arguments=""))
        )
        if tool.get("id"):
            require(not item["id"] or item["id"] == tool["id"], "tool id mismatch")
            item["id"] = tool["id"]
        fn = tool.get("function") or {}
        for field in ("name", "arguments"):
            if fn.get(field):
                item["function"][field] += fn[field]


def scripted(trace):
    if len(trace) == 1:
        name, params = "page", {}
    else:
        value = json.loads(trace[-1]["content"])
        if len(trace) == 3:
            (event,) = [e for e, b in value["rows"] if b == 999]
            name, params = "trace_payments", {"event": event}
        else:
            hit = value.get("hits", 0) > 0 or any(
                b == 998 for _, b in value.get("rows", [])
            )
            name, params = "finish", {"answer": "yes" if hit else "no"}
    return [
        dict(
            id=f"local-{len(trace)}",
            type="function",
            function=dict(name=name, arguments=json.dumps(params)),
        )
    ]


class Chat:
    def __init__(self, client, record, args):
        self.client = client
        self.r = record
        self.args = args
        self.prompts = []
        self.tools = []
        self.functions = []

    async def __call__(self, trace, rank, salt):
        if self.args.engine == "scripted":
            return scripted(trace)
        ref = self.args.engine == "reference"
        body = dict(
            model=self.args.model,
            messages=trace,
            tools=TOOLS,
            tool_choice="auto",
            stream=True,
            stream_options={"include_usage": True},
            seed=42,
            temperature=0,
            max_tokens=192,
        )
        headers = {}
        if ref:
            body.update(
                cache_salt=salt,
                return_token_ids=True,
                chat_template_kwargs={"enable_thinking": False},
            )
            headers["X-data-parallel-rank"] = str(rank)
        timing = {"rank": rank if ref else None}
        self.r["calls"].append(timing)
        parts = {}
        ids = 0
        prompt = []
        done = False
        timing["start"] = clock()
        async with self.client.stream(
            "POST", "/v1/chat/completions", json=body, headers=headers
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                now = clock()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if ref:
                    require(event.get("model") == self.args.model, "model identity")
                if event.get("prompt_token_ids"):
                    prompt = event["prompt_token_ids"]
                if u := event.get("usage"):
                    timing.update(
                        prompt=u.get("prompt_tokens"),
                        cached=(u.get("prompt_tokens_details") or {}).get(
                            "cached_tokens"
                        ),
                        generated=u.get("completion_tokens"),
                    )
                    if ref and not event["choices"]:
                        m = event["metrics"]
                        timing.update(
                            queue=m["queue_time_ms"],
                            prefill=m["time_to_first_token_ms"],
                            generation=m["generation_time_ms"],
                        )
                if not event["choices"]:
                    continue
                (choice,) = event["choices"]
                tokens = choice.get("token_ids") or []
                if tokens:
                    timing.setdefault("first", now)
                    timing["last"] = now
                    ids += len(tokens)
                merge(parts, choice["delta"])
        timing["end"] = clock()
        require(done, "incomplete output stream")
        if ref:
            require(
                ids > 0 and ids == timing.get("generated"), "missing stream token IDs"
            )
            require(
                type(timing.get("cached")) is int
                and 0 <= timing["cached"] <= timing["prompt"],
                "cached token count",
            )
            self.prompts.append(prompt)
        return [parts[i] for i in sorted(parts)]


async def play(r, dx, chat, kind, variant, route, salt):
    source = r["a"] + 1 if r["varied"] else None
    r["question"] = question(source)
    trace = [dict(role="user", content=r["question"])]
    event = None
    for i, op in enumerate(("page", "trace_payments", "finish"), 1):
        parts = await chat(trace, route(), salt)
        require(len(parts) == 1, "expected one function")
        fn = parts[0]["function"]
        require(fn["name"] == op and parts[0]["id"], "unexpected function")
        args = json.loads(fn["arguments"])
        task = dict(op=op, turn=i, start=clock(), queries=[])
        r["tools"].append(task)
        chat.functions.append(dict(name=op, arguments=args))
        if i == 3:
            require(
                set(args) == {"answer"} and args["answer"] in ("yes", "no"),
                "finish format",
            )
            task["stop"] = clock()
            return
        if i == 1:
            require(args == {}, "page arguments")
        else:
            require(args == {"event": event}, "unbound event")
        template = "page" if i == 1 else kind
        stmt, params = spec(r["degree"], variant, template, source)
        r["db_inflight"] = True
        r["statement"] = (op, template, stmt, params)
        async with dx.session(database="neo4j", default_access_mode=READ_ACCESS) as s:
            result, history, _ = await read_tool(
                s,
                task,
                stmt,
                params,
                template,
                2048 if i == 2 and variant == "fallback" else None,
                r,
            )
        params = (
            history[0]["parameters"]
            if len(history) == 1
            else [a["parameters"] for a in history]
        )
        r["db_inflight"] = False
        if i == 1:
            (event,) = [e for e, b in result if b == 999]
            require(event == params["event"] and len(result) == 16, "page scope")
        else:
            require(len(result) == (K if kind == "D" else 1), "trace size")
        value = (
            dict(examined=result[0][0], hits=result[0][1])
            if i == 2 and kind == "C"
            else dict(rows=result, more=False)
        )
        reply = json.dumps(value, separators=(",", ":"))
        task["stop"] = clock()
        trace.extend(
            [
                dict(role="assistant", content="", tool_calls=parts),
                dict(role="tool", tool_call_id=parts[0]["id"], content=reply),
            ]
        )
        chat.tools.append((op, template, stmt, params, reply))
        r["fingerprints"].append(sig(value))
