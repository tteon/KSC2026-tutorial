"""Optional five-table export for replay and instrumented runs."""

import pyarrow as pa
import pyarrow.parquet as pq
from summarize import TYPES

s = pa.string()
i = pa.int64()
f = pa.float64()
PARAMS = dict(
    concurrency=i, hop_depth=i, via_hub=pa.bool_(), neo4j_cache=s, kv_capacity=i
)
SCHEMAS = {
    "runs": pa.schema(
        dict(
            run_id=s,
            status=s,
            **PARAMS,
            e2e_p50_ms=f,
            e2e_p99_ms=f,
            **{f"{kind}_p{p}_ms": f for kind in TYPES for p in [50, 99]},
            dominant_bottleneck=s,
        )
    ),
    "spans": pa.schema(
        dict(
            run_id=s,
            agent_id=i,
            turn=i,
            span_type=s,
            t_start_ns=i,
            t_end_ns=i,
            attrs=s,
            span_id=s,
            parent_span_id=s,
        )
    ),
    "vllm_metrics": pa.schema(
        dict(
            run_id=s,
            ts_ns=i,
            num_running=i,
            num_waiting=i,
            kv_cache_usage=f,
            prefix_cache_hit_rate=f,
            preemptions=i,
        )
    ),
    "bolt_probe": pa.schema(dict(run_id=s, ts_ns=i, rtt_ns=i)),
}


for key in ("start_mode", "routing", "query_variant", "round_id"):
    SCHEMAS["runs"] = SCHEMAS["runs"].append(pa.field(key, s))
SCHEMAS["gpu_metrics"] = pa.schema(dict(run_id=s, ts_ns=i, gpu_id=i, sm_active=f))


def write(out, tables):
    for name, schema in SCHEMAS.items():
        table = pa.Table.from_pylist(tables[name], schema=schema)
        table.validate(full=True)
        pq.write_table(table, out / (name + ".parquet"))
