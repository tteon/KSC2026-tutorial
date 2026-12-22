#!/usr/bin/env bash
# Dedicated three-GPU host only. Does not manage other services.
set -eu
: "${MODEL_PATH:?Set MODEL_PATH to a local snapshot directory. See README.md}"
export VLLM_USE_RUST_FRONTEND=0
exec vllm serve "$MODEL_PATH" \
 --served-model-name deepseek-v4.1-flash-1214 --port 8010 --host 127.0.0.1 \
 --api-server-count 1 --tensor-parallel-size 1 --enable-prompt-tokens-details \
 --enable-auto-tool-choice --enable-prefix-caching --max-num-seqs 64 \
 --max-model-len 32768 --max-num-batched-tokens 8192 --async-scheduling \
 --data-parallel-size 3 --enable-expert-parallel --gpu-memory-utilization 0.90 \
 --tokenizer-mode deepseek_v41 --kv-cache-dtype fp8 \
 --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
 --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
 --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
 --kv-cache-metrics --kv-cache-metrics-sample 1.0 --kv-cache-memory-bytes 1073741824 \
 --enable-per-request-metrics --swa-bounded-replay
