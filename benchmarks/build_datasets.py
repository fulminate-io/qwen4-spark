#!/usr/bin/env python3
"""Build and freeze the fixed benchmark, 20-prompt exact-match check, and 50-question GSM8K sets.
Run ONCE inside the vllm/vllm-openai:qwen4 container (so the exact Qwen4 tokenizer sizes the prompts).
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

DEFAULT_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent

DEFAULT_LONG_SEED_TEXT = """# Distributed Storage and Inference Architecture Specification

## 1. Unified Memory Bandwidth and Paged KV Cache Layout
Modern unified-memory accelerators expose a single physical DRAM pool to both host cores and GPU compute engines.
When serving sparse Mixture-of-Experts language models at batch size one, decode throughput is bounded by the
number of weight and recurrent-state bytes transferred across the memory controller per token emitted.
Every byte read for routed experts, shared experts, dense projections, HyperConnection mixing matrices,
and speculative drafting heads directly stretches the per-step wall-clock cycle.

### 1.1 Speculative Verification Fanout
Under multi-token prediction with draft length k, each verification forward pass evaluates M = k + 1 tokens in
parallel. While dense projections amortize their weight reads across all M tokens, sparse MoE layers activate
independent top-K experts per token. When an expert table has 256 experts and top-8 routing, the expected number
of unique active experts per layer follows the occupancy formula E_unique(M) = 256 * (1 - (248/256)^M), rising
from 8.0 at M=1 to roughly 30.6 at M=4 and 57.5 at M=8.

### 1.2 Recurrent Linear-Attention State Checkpointing
Hybrid architectures interleave full softmax attention with gated delta-net (GDN) linear-attention layers.
During speculative verification, naive rollback copies the full FP32 recurrent state matrix for every intermediate
draft position, multiplying state write traffic by M across dozens of recurrent layers. Storing a single periodic
checkpoint h0 and replaying only the compact input deltas removes the intermediate write traffic while keeping
recurrence arithmetic bit-exact in FP32.

### 1.3 Precision Sensitivity Across Subsystems
Not all model components tolerate aggressive low-bit quantization equally. Self-attention projections and the
first and last MoE layers sit closest to token embeddings and output logits and exhibit the highest sensitivity
to quantization error. Middle MoE layers, dense feed-forward blocks, and draft-only vocabulary shortlists can be
compressed aggressively using Hadamard rotation and MSE-optimal symmetric scaling without degrading downstream
math reasoning accuracy.
"""


def tok_len(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def slice_to_tokens(tok, text: str, target_tokens: int) -> str:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) < target_tokens:
        # Repeat cleanly with section headers until >= target_tokens
        parts = []
        idx = 1
        while len(ids) < target_tokens:
            chunk = f"\n\n--- Archive Section {idx} ---\n\n{text}"
            parts.append(chunk)
            ids = tok.encode(text + "".join(parts), add_special_tokens=False)
            idx += 1
        text = text + "".join(parts)
    ids = tok.encode(text, add_special_tokens=False)[:target_tokens]
    return tok.decode(ids, skip_special_tokens=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "bench", "gsm8k"], default="all")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID, help="HuggingFace model ID or local snapshot path")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Directory to write prompts_*.json")
    ap.add_argument("--long-text-file", default=None, help="Optional UTF-8 source document for 8K/64K prompts")
    ap.add_argument("--gsm8k-parquet", default=None, help="Optional local GSM8K test parquet (else loads via datasets)")
    ap.add_argument("--local-files-only", action="store_true", help="Do not hit network when loading tokenizer")
    args = ap.parse_args()
    OUT_DIR = Path(args.out_dir).resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.part in ("all", "bench"):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=args.local_files_only)
        q09_text = Path(args.long_text_file).read_text(encoding="utf-8") if args.long_text_file else DEFAULT_LONG_SEED_TEXT
    else:
        tok = None
        q09_text = ""

    if args.part in ("all", "gsm8k"):
        if args.gsm8k_parquet:
            import pyarrow.parquet as pq
            rows = pq.read_table(args.gsm8k_parquet).to_pylist()[:50]
        else:
            from datasets import load_dataset
            ds = load_dataset("openai/gsm8k", "main", split="test")
            rows = [ds[i] for i in range(50)]
        graded50 = []
        for idx, row in enumerate(rows):
            m = re.search(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", row["answer"])
            if not m:
                raise RuntimeError(f"Could not parse GSM8K gold answer at idx={idx}: {row['answer']!r}")
            gold = m.group(1).replace(",", "").strip()
            graded50.append(
                {
                    "id": f"gsm8k_{idx:02d}",
                    "question": row["question"],
                    "gold": gold,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"{row['question']}\n\n"
                                "Solve carefully and end your response with a single line in the exact format:\n"
                                "Final Answer: <number>"
                            ),
                        }
                    ],
                }
            )
        out_path = OUT_DIR / "prompts_graded50.json"
        raw = json.dumps(graded50, indent=2, ensure_ascii=False) + "\n"
        out_path.write_text(raw, encoding="utf-8")
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        print(f"Wrote {out_path} ({len(graded50)} items, {len(raw)} bytes, sha256={sha})")
        if args.part == "gsm8k":
            return

    # 1. Fixed 5-prompt benchmark set
    short_context = (
        "You are designing a high-throughput distributed write-ahead log (WAL) and replication engine "
        "in Go for a multi-tenant metadata store running on NVMe SSDs across three availability zones. "
        "Each tenant submits small transactional batches (2 KiB to 64 KiB) that must survive single-zone "
        "power loss, rolling kernel upgrades, and transient network partitions without violating linearizability "
        "or losing committed writes. The cluster maintains Raft consensus groups sharded by key range, with "
        "group commit batching on the leader, pipelined AppendEntries RPCs, CRC32C checksums per record, "
        "pre-allocated 64 MiB segment files using fallocate and fdatasync, and bounded follower catch-up via "
        "snapshot streaming. Recently, tail latency at p99.9 jumped from 8 ms to 140 ms whenever background "
        "compaction ran concurrently with log truncation and snapshot transfers, while sustained write IOPS "
        "plateaued at 35% of the NVMe device's rated sequential bandwidth. Furthermore, operators noticed that "
        "during leader step-down under asymmetric packet loss, followers occasionally triggered cascading "
        "elections because PreVote timeouts raced with stalled disk flushes on the outgoing leader. "
        "Provide a detailed, concrete engineering design covering: "
        "(1) group-commit batching and io_uring/fdatasync write-path isolation to prevent compaction interference, "
        "(2) segment lifecycle, torn-write recovery, and checksum verification order on crash restart, "
        "(3) follower catch-up flow control and snapshot throttling so tail latency stays under 15 ms p99.9, "
        "(4) PreVote / CheckQuorum / lease-read safeguards against asymmetric-partition election storms, and "
        "(5) exact telemetry counters and histograms needed to prove each fix worked in production."
    )
    # Pad short_context cleanly to ~500 tokens
    short_pad = (
        " Assume 10 Gbps inter-AZ links with 0.8 ms RTT, 64-core EPYC nodes with 256 GiB RAM, "
        "two enterprise Gen4 NVMe drives in RAID-0 or independent WAL/SST split, Linux 6.8 with ext4 or XFS, "
        "400 active Raft groups per node, average 120 writes/sec per hot group, 8 KiB median batch payload, "
        "and strict SLOs: p50 <= 3 ms, p99 <= 12 ms, p99.9 <= 20 ms, RPO = 0, RTO <= 5 s. "
        "Explicitly analyze memory-copy overhead, buffer pooling, mutex contention on the log index, "
        "kernel page-cache dirty ratio writeback stalls, NVMe submission queue depth, direct I/O alignment "
        "requirements, and how to test failure injection deterministically without flaky wall-clock timers. "
        "Give thorough, well-structured technical prose with concrete data structures and formulas."
    )
    short_prompt = short_context + short_pad

    medium_doc = slice_to_tokens(tok, q09_text, 7850)
    medium_prompt = (
        "Below is an excerpt from a technical codebase and design corpus (~8K tokens). "
        "Analyze it carefully and produce a comprehensive engineering review covering: "
        "(1) the core architecture, components, and invariants described in the excerpt, "
        "(2) potential failure modes, edge cases, and concurrency or state-management hazards, "
        "(3) concrete performance bottlenecks and memory/allocation patterns visible in the text, and "
        "(4) a prioritized list of five concrete improvements with rationale and verification steps.\n\n"
        f"<document>\n{medium_doc}\n</document>"
    )

    long_doc = slice_to_tokens(tok, q09_text, 63850)
    long_prompt = (
        "Below is a long technical document (~64K tokens). Read the entire document from start to finish "
        "and produce a thorough, structured synthesis covering: "
        "(1) an executive map of the major sections and subsystems covered across the full document, "
        "(2) the five most critical design constraints or invariants and where they appear, "
        "(3) cross-cutting failure modes, edge cases, or subtle interactions between early and late sections, "
        "(4) concrete testing and verification gaps, and "
        "(5) a ranked engineering action plan with measurable acceptance criteria.\n\n"
        f"<document>\n{long_doc}\n</document>"
    )

    tool_call_tools = [
        {
            "type": "function",
            "function": {
                "name": "query_metrics",
                "description": "Query Prometheus metrics for a service over a time range.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string", "description": "Service name"},
                        "metric": {"type": "string", "description": "PromQL expression"},
                        "window": {"type": "string", "description": "Lookback window e.g. 15m, 1h, 6h"},
                    },
                    "required": ["service", "metric", "window"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fetch_logs",
                "description": "Fetch recent structured log entries matching a severity and substring filter.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "level": {"type": "string", "enum": ["debug", "info", "warn", "error"]},
                        "contains": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["service", "level"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_deploy",
                "description": "Inspect the recent deployments and config diffs for a service.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "count": {"type": "integer"},
                    },
                    "required": ["service"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_sql_readonly",
                "description": "Execute a read-only diagnostic SQL query against the replica database.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "database": {"type": "string"},
                        "sql": {"type": "string"},
                    },
                    "required": ["database", "sql"],
                },
            },
        },
    ]
    tool_call_prompt = (
        "Incident triage: starting 25 minutes ago at 14:05 UTC, checkout-api p99 latency jumped from "
        "45 ms to 2.8 seconds and 503 error rate climbed from 0.01% to 4.7% in us-east-1. "
        "Downstream payments-worker reports normal CPU (22%) and memory (48%), while the primary "
        "Postgres cluster orders-db shows active connections pegged at 400/400 and lock waits rising. "
        "A new release of checkout-api (v2.19.4) finished rolling out at 14:01 UTC, changing the "
        "cart-reservation transaction isolation path and adding an idempotency key lookup. "
        "Before taking any remediation action, first gather diagnostic evidence in parallel using the "
        "available tools: check checkout-api error logs, inspect recent checkout-api deployments, query "
        "p99 latency and DB connection pool wait metrics over the last 1h, and run a read-only SQL "
        "diagnostic against orders-db to inspect blocked queries and lock holders in pg_stat_activity "
        "and pg_locks. Briefly explain your triage plan and invoke the diagnostic tools now."
    )

    code_prompt = (
        "Write a complete, production-quality, self-contained Python 3.12 implementation of a thread-safe "
        "in-memory segmented LRU-K (K=2) cache with per-entry TTL, byte-size capacity limit, stale-while-revalidate "
        "support, singleflight coalescing for concurrent cache misses on the same key, and deterministic "
        "monotonic-clock injection for testing. Requirements:\n"
        "1. O(1) average time for get, put, delete, and eviction using doubly-linked lists per segment.\n"
        "2. Accurate byte accounting: updating an existing key adjusts total bytes atomically; an entry "
        "larger than max_bytes is rejected with ValueError without mutating existing entries.\n"
        "3. Promotion rule: first access places entry in probationary (history=1) list; second access "
        "within a configurable correlation window promotes to protected (history=2) list; eviction "
        "prefers expired entries first, then probationary LRU, then protected LRU.\n"
        "4. Singleflight get_or_load(key, loader, ttl, size_fn): if N threads miss on the same key "
        "simultaneously, loader runs exactly once; if loader raises, all waiting callers observe the "
        "exception and the key is not poisoned.\n"
        "5. Include a clean Stats dataclass (hits, misses, coalesced, evictions, expirations, current_bytes, "
        "entry_count) and a comprehensive unittest suite covering concurrency, eviction order, TTL expiry, "
        "singleflight error propagation, and byte-limit invariants."
    )

    bench_prompts = [
        {
            "id": "short",
            "messages": [{"role": "user", "content": short_prompt}],
            "approx_prompt_tokens": tok_len(tok, short_prompt),
        },
        {
            "id": "medium",
            "messages": [{"role": "user", "content": medium_prompt}],
            "approx_prompt_tokens": tok_len(tok, medium_prompt),
        },
        {
            "id": "long",
            "messages": [{"role": "user", "content": long_prompt}],
            "approx_prompt_tokens": tok_len(tok, long_prompt),
        },
        {
            "id": "tool_call",
            "messages": [{"role": "user", "content": tool_call_prompt}],
            "tools": tool_call_tools,
            "approx_prompt_tokens": tok_len(tok, tool_call_prompt),
        },
        {
            "id": "code",
            "messages": [{"role": "user", "content": code_prompt}],
            "approx_prompt_tokens": tok_len(tok, code_prompt),
        },
    ]

    # 2. Fixed 20-prompt exact-match check set (diverse domains, max_tokens=256)
    check20_specs = [
        ("c01_math", "Solve step by step and give the exact fraction: If 3x - 7 = 2(x + 5) - 4/3, what is x?"),
        ("c02_code_py", "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping closed intervals and handles empty input."),
        ("c03_code_go", "Write a Go function `ReverseRunes(s string) string` that correctly reverses multi-byte UTF-8 strings without corrupting runes."),
        ("c04_sql", "Write a PostgreSQL query to find the top 3 customers by total order amount in 2025 from tables `customers(id, name)` and `orders(id, customer_id, amount_cents, created_at)` excluding cancelled orders (`status = 'cancelled'`)."),
        ("c05_logic", "Three boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. You may draw one fruit from one box without looking inside. Which box do you pick from and how do you deduce all three true labels?"),
        ("c06_json", "Extract the structured fields as strict JSON with keys `host`, `port`, `tls`, `retries` (and no markdown fences) from: 'Connect to db-primary.internal on port 5432 with TLS enabled and up to 4 retries.'"),
        ("c07_algo", "Explain why binary search on a rotated sorted array with duplicate elements degrades to O(n) in the worst case, and give a concrete input showing it."),
        ("c08_sys", "Explain the difference between `fsync` and `fdatasync` on Linux and why creating a new file also requires fsyncing its parent directory."),
        ("c09_net", "Why does TCP TIME_WAIT last 2*MSL, and why is setting `net.ipv4.tcp_tw_recycle` dangerous behind NAT?"),
        ("c10_conc", "Identify the bug in double-checked locking without memory barriers in C++ and show the correct C++11 `std::atomic` fix."),
        ("c11_regex", "Write a regular expression that matches valid IPv4 addresses without leading zeros (e.g. 192.168.0.1 valid, 192.168.01.1 invalid) and briefly explain each group."),
        ("c12_ml", "Compare FP8 E4M3 and E5M2 formats: bit layout, dynamic range, precision, and why E4M3 is preferred for weights/activations while E5M2 is often used for gradients."),
        ("c13_gpu", "Why is single-request autoregressive LLM decoding typically memory-bandwidth bound rather than compute bound, and how does speculative decoding change arithmetic intensity?"),
        ("c14_diff", "Given two sorted arrays A and B of lengths m and n, describe an O(m+n) algorithm to compute elements present in A but not B while deduplicating output."),
        ("c15_sec", "Explain why comparing HMAC digests with `==` instead of constant-time comparison introduces a timing side channel, and how an attacker exploits it."),
        ("c16_git", "Explain the exact difference between `git merge --ff-only`, `git rebase`, and `git cherry-pick` in terms of commit SHAs and parent pointers."),
        ("c17_num", "Why can summing one million small floats into a float32 accumulator lose precision, and how does Kahan summation fix it? Give a 6-line Python snippet."),
        ("c18_dist", "In Raft, why is a leader forbidden from committing log entries from previous terms purely by counting replicas, and how does committing a current-term entry resolve it?"),
        ("c19_bash", "Explain why `cmd && echo OK || echo FAIL` can print `FAIL` even when `cmd` succeeded if `echo OK` fails, and why piping `cmd | head -n 5` hides `cmd`'s exit status without `pipefail`."),
        ("c20_tool", "Call `query_metrics` for service `billing-api` with metric `rate(http_requests_total{status=~\"5..\"}[5m])` over window `1h`."),
    ]
    check20 = []
    for cid, text in check20_specs:
        entry = {"id": cid, "messages": [{"role": "user", "content": text}]}
        if cid == "c20_tool":
            entry["tools"] = [tool_call_tools[0]]
        check20.append(entry)

    to_write = [
        ("prompts_bench.json", bench_prompts),
        ("prompts_check20.json", check20),
    ]
    if args.part == "all":
        import pyarrow.parquet as pq

        table = pq.read_table(GSM8K_PARQUET)
        rows = table.to_pylist()[:50]
        graded50 = []
        for idx, row in enumerate(rows):
            m = re.search(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", row["answer"])
            if not m:
                raise RuntimeError(f"Could not parse GSM8K gold answer at idx={idx}: {row['answer']!r}")
            gold = m.group(1).replace(",", "").strip()
            graded50.append(
                {
                    "id": f"gsm8k_{idx:02d}",
                    "question": row["question"],
                    "gold": gold,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"{row['question']}\n\n"
                                "Solve carefully and end your response with a single line in the exact format:\n"
                                "Final Answer: <number>"
                            ),
                        }
                    ],
                }
            )
        to_write.append(("prompts_graded50.json", graded50))

    for fname, obj in to_write:
        out_path = OUT_DIR / fname
        raw = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
        out_path.write_text(raw, encoding="utf-8")
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        print(f"Wrote {out_path} ({len(obj)} items, {len(raw)} bytes, sha256={sha})")

    print("\nBenchmark prompt token counts (exact Qwen4 tokenizer, text content only):")
    for p in bench_prompts:
        print(f"  {p['id']:10s}: {p['approx_prompt_tokens']} tokens")


if __name__ == "__main__":
    main()
