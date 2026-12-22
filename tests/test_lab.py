import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from protocol import jobs, source_edges, spec, oracle, decision
from replay import replay, frames
from protocol import ROOT, MODEL


class Contract(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            cells = replay(Path(temp))
            self.assertEqual(sum(c["ok"] for c in cells.values()), 309)
            self.assertEqual(len(jobs()), 132)

    def test_window_and_source(self):
        for d in (1000, 10000, 100000):
            self.assertEqual(
                [len(oracle(d, w)) for w in (512, 1024, 2048)], [412, 924, 1024]
            )
            self.assertEqual(decision(oracle(d)), [[1024, 1]])
            for src in range(1, 5):
                edges = source_edges(d, src)
                _, p = spec(d, "base", "C", src)
                self.assertEqual(
                    [e[3] for e in edges if e[1] == 999 and e[2] < p["hi"]],
                    [p["event"]],
                )

    def test_bolt_tolerance(self):
        with (ROOT / "reference/timing.jsonl").open() as f:
            a = json.loads(next(f))["agents"][0]
        q = a["tools"][0]["queries"][0]
        q.update(server_available_ms=1, server_consumed_ms=0, stop=q["start"])
        _, spans = frames(jobs()[0], a)
        unknown = [s for s in spans if s["t_start_ns"] is None]
        self.assertEqual(
            json.loads(unknown[0]["attrs"])["reason"], "server_ms_resolution"
        )
        q.update(server_available_ms=2, stop=q["start"] + 999999)
        with self.assertRaisesRegex(ValueError, "Bolt"):
            frames(jobs()[0], a)


class Stream(unittest.IsolatedAsyncioTestCase):
    async def test_reference_and_chat_wire(self):
        try:
            import httpx
            from agent import Chat
        except ModuleNotFoundError as ex:
            self.skipTest(str(ex))
        for mode in ("chat", "reference"):

            def handler(request):
                body = json.loads(request.content)
                self.assertEqual(body["max_tokens"], 192)
                self.assertEqual(body["tools"][0]["function"]["name"], "page")
                self.assertEqual(
                    request.headers.get("X-data-parallel-rank"),
                    "1" if mode == "reference" else None,
                )
                events = []
                for idx, char in enumerate("{}"):
                    part = dict(index=0, function=dict(arguments=char))
                    if idx == 0:
                        part.update(id="test")
                        part["function"]["name"] = "page"
                    events.append(
                        dict(
                            choices=[dict(delta=dict(tool_calls=[part]), token_ids=[1])]
                        )
                    )
                events.append(
                    dict(
                        choices=[],
                        usage=dict(
                            prompt_tokens=10,
                            completion_tokens=2,
                            prompt_tokens_details=dict(cached_tokens=0),
                        ),
                        metrics=dict(
                            queue_time_ms=0,
                            time_to_first_token_ms=0,
                            generation_time_ms=0,
                        ),
                    )
                )
                text = (
                    "".join(
                        "data: " + json.dumps(dict(e, model=MODEL)) + "\n\n"
                        for e in events
                    )
                    + "data: [DONE]\n\n"
                )
                return httpx.Response(200, text=text)

            async with httpx.AsyncClient(
                base_url="http://localhost", transport=httpx.MockTransport(handler)
            ) as client:
                c = Chat(
                    client, dict(calls=[]), SimpleNamespace(engine=mode, model=MODEL)
                )
                reply = await c([], 1, "test")
                self.assertEqual(reply[0]["function"]["arguments"], "{}")
