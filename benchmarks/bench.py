#!/usr/bin/env python3
"""Fixed Qwen4-35B-A3B-FP8 benchmark, check20, graded50, and sustained thermal runner.
Built once at iteration 0 (including GPU compute, memory, and bandwidth telemetry); never modified mid-climb.
"""
import argparse
import asyncio
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

BASE_URL = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8104")
MODEL_NAME = os.environ.get("VLLM_MODEL_NAME", "qwen4-35b-a3b")
API_KEY_FILE = Path(os.environ["VLLM_API_KEY_FILE"]) if os.environ.get("VLLM_API_KEY_FILE") else None
QWEN4_DIR = Path(os.environ.get("QWEN4_DIR", str(Path(__file__).resolve().parent.parent)))
TUNE_DIR = Path(os.environ.get("BENCH_DIR", str(Path(__file__).resolve().parent)))

SEED = 42
TEMPERATURE = 0.0
REASONING_EFFORT = "low"
BENCH_MAX_TOKENS = 1024
CHECK20_MAX_TOKENS = 256
GRADED50_MAX_TOKENS = 1024

# Verified from Qwen/Qwen4-35B-A3B-FP8 safetensors headers (snapshot 96ea0a85):
# - Active target weights (batch=1, 1 token, 8/256 FP8 routed experts + BF16 dense + BF16 lm_head): 5.640 GB
# - Active MTP draft step (8/256 FP8 experts 0.025 GB + dense 0.107 GB + lm_head):
#     BF16 lm_head (1.017 GB) -> 1.149 GB
#     FP8  lm_head (0.509 GB) -> 0.641 GB
#     NVFP4 lm_head (0.254 GB) -> 0.386 GB
# - GB10 theoretical unified LPDDR5x peak bandwidth: 273.0 GB/s
W_TARGET_ACTIVE_GB = 5.640
W_MTP_DENSE_AND_EXPERTS_GB = 0.132
W_LM_HEAD_BYTES_GB = {"bf16": 1.017, "fp8": 0.509, "nvfp4": 0.254}
GB10_PEAK_MEM_BW_GBS = 273.0


def load_api_key() -> str | None:
    if os.environ.get("VLLM_API_KEY"):
        return os.environ["VLLM_API_KEY"]
    if API_KEY_FILE is not None and API_KEY_FILE.exists():
        for line in API_KEY_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("VLLM_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        key, val_s = parts
        try:
            val = float(val_s)
        except ValueError:
            continue
        out[key] = val
    return out


async def fetch_metrics(client: httpx.AsyncClient, headers: dict[str, str]) -> dict[str, float]:
    r = await client.get(f"{BASE_URL}/metrics", headers=headers, timeout=15.0)
    r.raise_for_status()
    return parse_prometheus_metrics(r.text)


def sum_metric(m: dict[str, float], prefix: str) -> float:
    total = 0.0
    for k, v in m.items():
        name = k.split("{", 1)[0]
        if name == prefix:
            total += v
    return total


def extract_spec_deltas(before: dict[str, float], after: dict[str, float]) -> dict:
    drafts = sum_metric(after, "vllm:spec_decode_num_drafts_total") - sum_metric(
        before, "vllm:spec_decode_num_drafts_total"
    )
    draft_tokens = sum_metric(after, "vllm:spec_decode_num_draft_tokens_total") - sum_metric(
        before, "vllm:spec_decode_num_draft_tokens_total"
    )
    accepted_tokens = sum_metric(after, "vllm:spec_decode_num_accepted_tokens_total") - sum_metric(
        before, "vllm:spec_decode_num_accepted_tokens_total"
    )
    per_pos: dict[str, float] = {}
    for k, v in after.items():
        if k.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total"):
            delta = v - before.get(k, 0.0)
            m = re.search(r'position="(\d+)"', k)
            pos = m.group(1) if m else k
            per_pos[pos] = per_pos.get(pos, 0.0) + delta
    acc_rate = (accepted_tokens / draft_tokens) if draft_tokens > 0 else None
    mean_acc_len = (1.0 + accepted_tokens / drafts) if drafts > 0 else None
    return {
        "drafts": drafts,
        "draft_tokens": draft_tokens,
        "accepted_tokens": accepted_tokens,
        "acceptance_rate": round(acc_rate, 6) if acc_rate is not None else None,
        "mean_accepted_length": round(mean_acc_len, 4) if mean_acc_len is not None else None,
        "accepted_per_pos": {k: per_pos[k] for k in sorted(per_pos, key=lambda x: int(x) if x.isdigit() else 999)},
    }


def read_host_mem_total_mib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) // 1024
    return 0


def read_container_mem_mib(container: str = "qwen4-vllm") -> float | None:
    try:
        r = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode != 0:
            return None
        used_s = r.stdout.strip().split("/")[0].strip()
        m = re.match(r"([0-9.]+)\s*([KMG]i?B)", used_s)
        if not m:
            return None
        val, unit = float(m.group(1)), m.group(2)
        if unit.startswith("G"):
            return round(val * 1024.0, 1)
        if unit.startswith("M"):
            return round(val, 1)
        if unit.startswith("K"):
            return round(val / 1024.0, 1)
    except Exception:
        return None
    return None


class GpuTelemetrySampler:
    """4 Hz NVML sampler via nvidia-smi subprocess + periodic vLLM KV-cache gauge."""

    def __init__(self, interval_ms: int = 250):
        self.interval_ms = interval_ms
        self.samples: list[dict] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def start(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,clocks.current.graphics,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
            "-lms",
            str(self.interval_ms),
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) != 4:
                continue
            try:
                rec = {
                    "ts": time.time(),
                    "gpu_util_pct": float(parts[0]),
                    "clock_gr_mhz": float(parts[1]),
                    "power_w": float(parts[2]),
                    "gpu_temp_c": float(parts[3]),
                }
            except ValueError:
                continue
            with self._lock:
                self.samples.append(rec)

    def stop(self):
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2)

    def summarize(self, t_start: float, t_end: float) -> dict:
        with self._lock:
            win = [s for s in self.samples if t_start <= s["ts"] <= t_end]
        if not win:
            return {"samples": 0}
        utils = [s["gpu_util_pct"] for s in win]
        clks = [s["clock_gr_mhz"] for s in win]
        pwrs = [s["power_w"] for s in win]
        temps = [s["gpu_temp_c"] for s in win]
        sorted_u = sorted(utils)
        p95_idx = min(len(sorted_u) - 1, int(0.95 * len(sorted_u)))
        return {
            "samples": len(win),
            "gpu_util_mean_pct": round(statistics.mean(utils), 2),
            "gpu_util_p95_pct": round(sorted_u[p95_idx], 2),
            "gpu_util_max_pct": round(max(utils), 2),
            "gpu_clock_mean_mhz": round(statistics.mean(clks), 1),
            "gpu_clock_min_mhz": round(min(clks), 1),
            "gpu_clock_max_mhz": round(max(clks), 1),
            "gpu_power_mean_w": round(statistics.mean(pwrs), 2),
            "gpu_power_max_w": round(max(pwrs), 2),
            "gpu_temp_max_c": round(max(temps), 1),
        }


def read_guard_window(t_start: float, t_end: float) -> dict:
    csv_path = QWEN4_DIR / "guard-host.csv"
    trip_path = QWEN4_DIR / "guard-trip.txt"
    mem_total_mib = read_host_mem_total_mib()
    peak_c = None
    min_mem_mib = None
    max_mem_mib = None
    samples = 0
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 3 or row[0] == "unix_s":
                    continue
                try:
                    ts = float(row[0])
                    hc = float(row[1])
                    mm = int(float(row[2]))
                except ValueError:
                    continue
                if t_start <= ts <= t_end:
                    samples += 1
                    if peak_c is None or hc > peak_c:
                        peak_c = hc
                    if min_mem_mib is None or mm < min_mem_mib:
                        min_mem_mib = mm
                    if max_mem_mib is None or mm > max_mem_mib:
                        max_mem_mib = mm
    trip_text = trip_path.read_text(encoding="utf-8").strip() if trip_path.exists() else None
    peak_used_mib = (mem_total_mib - min_mem_mib) if (mem_total_mib and min_mem_mib is not None) else None
    return {
        "guard_samples": samples,
        "peak_temp_c": peak_c,
        "min_mem_available_mib": min_mem_mib,
        "host_mem_total_mib": mem_total_mib,
        "host_mem_used_peak_mib": peak_used_mib,
        "guard_tripped": trip_text is not None,
        "guard_trip_text": trip_text,
    }


def parse_load_info() -> dict:
    info = {
        "gpu_kv_cache_tokens": None,
        "gpu_kv_cache_gib": None,
        "load_time_s": None,
        "consumed_mem_gib": None,
        "cudagraph_mem_gib": None,
        "peak_activation_gib": None,
    }
    log_path = QWEN4_DIR / "vllm-load.log"
    if log_path.exists():
        txt = log_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", txt)
        if m:
            info["gpu_kv_cache_tokens"] = int(m.group(1).replace(",", ""))
        m2 = re.search(
            r"Actual usage is ([0-9.]+) GiB for consumed memory .*?([0-9.]+) GiB for peak activation, and ([0-9.]+) GiB for CUDAGraph",
            txt,
        )
        if m2:
            info["consumed_mem_gib"] = float(m2.group(1))
            info["peak_activation_gib"] = float(m2.group(2))
            info["cudagraph_mem_gib"] = float(m2.group(3))
        m3 = re.search(r"Extended KV cache to \d+ blocks \(([0-9.]+) GiB\)", txt)
        if m3:
            info["gpu_kv_cache_gib"] = float(m3.group(1))
    meta_path = TUNE_DIR / "last_load.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "load_time_s" in meta:
                info["load_time_s"] = meta["load_time_s"]
            if info["gpu_kv_cache_tokens"] is None and meta.get("gpu_kv_cache_tokens"):
                info["gpu_kv_cache_tokens"] = meta["gpu_kv_cache_tokens"]
        except Exception:
            pass
    return info


def estimate_c1_bandwidth(
    c1_results: list[dict], c1_spec: dict, settings: dict
) -> dict:
    """Analytical active-weight memory bandwidth model for batch=1 decode on GB10 (273 GB/s peak).
    Proxy note: NVML utilization.memory is 0% on GB10 unified LPDDR5x; this computes lower-bound
    model-weight bytes read per second from exact safetensors sizes + observed spec draft/verify counts.
    """
    valid = [r for r in c1_results if not r.get("error")]
    total_dec_s = sum(r["decode_s"] for r in valid)
    total_out_toks = sum(max(0, r["output_tokens"] - 1) for r in valid)
    if total_dec_s <= 0 or total_out_toks <= 0:
        return {}

    draft_lm_q = (settings.get("draft_lm_head_quantization") or "bf16").lower()
    w_draft = W_MTP_DENSE_AND_EXPERTS_GB + W_LM_HEAD_BYTES_GB.get(draft_lm_q, 1.017)

    drafts = c1_spec.get("drafts") or 0.0
    draft_tokens = c1_spec.get("draft_tokens") or 0.0
    if drafts > 0:
        # Each verify cycle: 1 target verify forward (>= W_TARGET_ACTIVE_GB) + K draft forwards (K * w_draft)
        # Note: target verify processes K+1 tokens, touching ~min(30, 8*(K+1)) unique experts -> extra expert bytes
        k = draft_tokens / drafts
        # Expected unique experts out of 256 for (k+1) tokens picking 8 each: 256 * (1 - (248/256)^(k+1))
        exp_unique = 256.0 * (1.0 - (248.0 / 256.0) ** (k + 1.0))
        extra_expert_gb = max(0.0, (exp_unique - 8.0) / 256.0 * 32.220)
        bytes_per_cycle_gb = (W_TARGET_ACTIVE_GB + extra_expert_gb) + k * w_draft
        est_dram_gb = drafts * bytes_per_cycle_gb
    else:
        # Non-speculative: 1 target forward per generated token
        est_dram_gb = total_out_toks * W_TARGET_ACTIVE_GB

    est_bw_gbs = est_dram_gb / total_dec_s
    effective_model_bw_gbs = (total_out_toks * W_TARGET_ACTIVE_GB) / total_dec_s
    return {
        "nvml_mem_util_supported": False,
        "gb10_peak_bw_gbs": GB10_PEAK_MEM_BW_GBS,
        "c1_est_weight_bw_gbs": round(est_bw_gbs, 2),
        "c1_est_weight_bw_pct_peak": round(100.0 * est_bw_gbs / GB10_PEAK_MEM_BW_GBS, 2),
        "c1_effective_model_bw_gbs": round(effective_model_bw_gbs, 2),
        "c1_draft_step_weight_gb": round(w_draft, 3),
        "c1_total_decode_s": round(total_dec_s, 3),
    }


async def stream_one(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    prompt_entry: dict,
    max_tokens: int,
    cache_salt: str | None = None,
    collect_text: bool = False,
) -> dict:
    payload: dict = {
        "model": MODEL_NAME,
        "messages": prompt_entry["messages"],
        "temperature": TEMPERATURE,
        "seed": SEED,
        "reasoning_effort": REASONING_EFFORT,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if "tools" in prompt_entry:
        payload["tools"] = prompt_entry["tools"]
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt

    t_start = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    t_first_unix: float | None = None
    t_last_unix: float | None = None
    prompt_tokens = 0
    output_tokens = 0
    finish_reason = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict] = {}
    delta_chunks = 0

    try:
        async with client.stream(
            "POST",
            f"{BASE_URL}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=60.0),
        ) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                return {
                    "prompt_id": prompt_entry["id"],
                    "error": f"HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')[:400]}",
                }
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_s = line[6:].strip()
                if data_s == "[DONE]":
                    break
                chunk = json.loads(data_s)
                if chunk.get("usage"):
                    u = chunk["usage"]
                    prompt_tokens = u.get("prompt_tokens", prompt_tokens)
                    output_tokens = u.get("completion_tokens", output_tokens)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                has_tok = False
                rc = delta.get("reasoning_content")
                if rc is None:
                    rc = delta.get("reasoning")
                if rc:
                    has_tok = True
                    if collect_text:
                        reasoning_parts.append(rc)
                ct = delta.get("content")
                if ct:
                    has_tok = True
                    if collect_text:
                        content_parts.append(ct)
                tcs = delta.get("tool_calls")
                if tcs:
                    has_tok = True
                    if collect_text:
                        for tc in tcs:
                            idx = tc.get("index", 0)
                            cur = tool_calls_acc.setdefault(idx, {"name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                cur["name"] += fn["name"]
                            if fn.get("arguments"):
                                cur["arguments"] += fn["arguments"]
                if has_tok:
                    now = time.perf_counter()
                    now_u = time.time()
                    if t_first is None:
                        t_first = now
                        t_first_unix = now_u
                    t_last = now
                    t_last_unix = now_u
                    delta_chunks += 1
    except Exception as exc:
        return {"prompt_id": prompt_entry["id"], "error": f"{type(exc).__name__}: {exc}"}

    t_end = t_last if t_last is not None else time.perf_counter()
    ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_s = (t_last - t_first) if (t_first is not None and t_last is not None) else 0.0
    total_s = t_end - t_start
    decode_tps = ((output_tokens - 1) / decode_s) if (output_tokens > 1 and decode_s > 0) else 0.0
    prefill_tps = (prompt_tokens / ttft_s) if (prompt_tokens > 0 and ttft_s > 0) else 0.0

    res = {
        "prompt_id": prompt_entry["id"],
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "delta_chunks": delta_chunks,
        "ttft_s": round(ttft_s, 6),
        "decode_s": round(decode_s, 6),
        "total_s": round(total_s, 6),
        "decode_tps": round(decode_tps, 3),
        "prefill_tps": round(prefill_tps, 2),
        "finish_reason": finish_reason,
        "t_first_unix": t_first_unix,
        "t_last_unix": t_last_unix,
        "error": None,
    }
    if collect_text:
        res["content"] = "".join(content_parts)
        res["reasoning"] = "".join(reasoning_parts)
        res["tool_calls"] = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
    return res


async def run_concurrent(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    prompt_entry: dict,
    concurrency: int,
    run_tag: str,
    max_tokens: int,
) -> dict:
    t0 = time.perf_counter()
    tasks = [
        stream_one(
            client,
            headers,
            prompt_entry,
            max_tokens=max_tokens,
            cache_salt=f"{run_tag}-c{concurrency}-s{i}",
            collect_text=False,
        )
        for i in range(concurrency)
    ]
    results = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t0
    errors = [r["error"] for r in results if r.get("error")]
    total_out = sum(r.get("output_tokens", 0) for r in results if not r.get("error"))
    total_prompt = sum(r.get("prompt_tokens", 0) for r in results if not r.get("error"))
    agg_out_tps = (total_out / wall_s) if wall_s > 0 else 0.0
    mean_ttft = statistics.mean(r["ttft_s"] for r in results if not r.get("error")) if not errors else None
    mean_dec_tps = (
        statistics.mean(r["decode_tps"] for r in results if not r.get("error")) if not errors else None
    )
    return {
        "concurrency": concurrency,
        "wall_s": round(wall_s, 4),
        "total_prompt_tokens": total_prompt,
        "total_output_tokens": total_out,
        "aggregate_output_tps": round(agg_out_tps, 3),
        "mean_ttft_s": round(mean_ttft, 4) if mean_ttft is not None else None,
        "mean_per_stream_decode_tps": round(mean_dec_tps, 3) if mean_dec_tps is not None else None,
        "errors": errors,
        "requests": results,
    }


async def mode_warmup(client: httpx.AsyncClient, headers: dict[str, str]):
    entry = {"id": "warmup", "messages": [{"role": "user", "content": "Reply with the word READY."}]}
    r = await stream_one(client, headers, entry, max_tokens=32, cache_salt=f"warmup-{time.time_ns()}")
    print(f"Warmup: out_tok={r.get('output_tokens')} ttft={r.get('ttft_s')}s err={r.get('error')}")
    if r.get("error"):
        sys.exit(1)


async def mode_bench(client: httpx.AsyncClient, headers: dict[str, str], args) -> dict:
    prompts = json.loads((TUNE_DIR / "prompts_bench.json").read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in prompts}
    settings = json.loads(args.settings_json)
    run_tag = f"{args.label}-{int(time.time())}-{args.run_idx}"

    gpu_sampler = GpuTelemetrySampler(interval_ms=250)
    gpu_sampler.start()
    kv_pct_samples: list[float] = []
    kv_stop = asyncio.Event()

    async def poll_kv_gauge():
        while not kv_stop.is_set():
            try:
                m = await fetch_metrics(client, headers)
                kv_pct_samples.append(sum_metric(m, "vllm:kv_cache_usage_perc") * 100.0)
            except Exception:
                pass
            try:
                await asyncio.wait_for(kv_stop.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    kv_task = asyncio.create_task(poll_kv_gauge())
    try:
        m_before = await fetch_metrics(client, headers)
        t_wall_start = time.time()

        t_c1_start = time.time()
        c1_results = []
        for p in prompts:
            r = await stream_one(
                client,
                headers,
                p,
                max_tokens=BENCH_MAX_TOKENS,
                cache_salt=f"{run_tag}-{p['id']}-c1",
                collect_text=False,
            )
            c1_results.append(r)
            print(
                f"  [c1 {p['id']:9s}] in={r.get('prompt_tokens')} out={r.get('output_tokens')} "
                f"ttft={r.get('ttft_s')}s prefill={r.get('prefill_tps')}t/s "
                f"dec_s={r.get('decode_s')}s dec={r.get('decode_tps')}t/s err={r.get('error')}"
            )
        t_c1_end = time.time()
        m_after_c1 = await fetch_metrics(client, headers)

        t_c4_start = time.time()
        c4 = await run_concurrent(client, headers, by_id["medium"], 4, run_tag, BENCH_MAX_TOKENS)
        t_c4_end = time.time()
        print(
            f"  [c4 medium   ] wall={c4['wall_s']}s out={c4['total_output_tokens']} "
            f"agg={c4['aggregate_output_tps']}t/s mean_stream={c4['mean_per_stream_decode_tps']}t/s errs={len(c4['errors'])}"
        )

        t_c8_start = time.time()
        c8 = await run_concurrent(client, headers, by_id["medium"], 8, run_tag, BENCH_MAX_TOKENS)
        t_c8_end = time.time()
        print(
            f"  [c8 medium   ] wall={c8['wall_s']}s out={c8['total_output_tokens']} "
            f"agg={c8['aggregate_output_tps']}t/s mean_stream={c8['mean_per_stream_decode_tps']}t/s errs={len(c8['errors'])}"
        )

        t_wall_end = time.time()
        m_after = await fetch_metrics(client, headers)
        container_mem_mib = read_container_mem_mib()
    finally:
        kv_stop.set()
        await kv_task
        gpu_sampler.stop()

    spec_all = extract_spec_deltas(m_before, m_after)
    spec_c1 = extract_spec_deltas(m_before, m_after_c1)
    guard = read_guard_window(t_wall_start, t_wall_end)
    load_info = parse_load_info()

    # Summarize GPU compute utilization strictly during decode windows of c1, plus full phases
    c1_decode_samples = []
    for r in c1_results:
        if r.get("t_first_unix") and r.get("t_last_unix"):
            for s in gpu_sampler.samples:
                if r["t_first_unix"] <= s["ts"] <= r["t_last_unix"]:
                    c1_decode_samples.append(s)
    if c1_decode_samples:
        u_vals = [s["gpu_util_pct"] for s in c1_decode_samples]
        p_vals = [s["power_w"] for s in c1_decode_samples]
        c_vals = [s["clock_gr_mhz"] for s in c1_decode_samples]
        gpu_c1_decode = {
            "samples": len(c1_decode_samples),
            "gpu_util_mean_pct": round(statistics.mean(u_vals), 2),
            "gpu_util_max_pct": round(max(u_vals), 2),
            "gpu_clock_mean_mhz": round(statistics.mean(c_vals), 1),
            "gpu_power_mean_w": round(statistics.mean(p_vals), 2),
            "gpu_power_max_w": round(max(p_vals), 2),
        }
    else:
        gpu_c1_decode = {"samples": 0}

    telemetry = {
        "gpu_overall": gpu_sampler.summarize(t_wall_start, t_wall_end),
        "gpu_c1_all": gpu_sampler.summarize(t_c1_start, t_c1_end),
        "gpu_c1_decode_only": gpu_c1_decode,
        "gpu_c4": gpu_sampler.summarize(t_c4_start, t_c4_end),
        "gpu_c8": gpu_sampler.summarize(t_c8_start, t_c8_end),
        "memory": {
            "host_mem_total_mib": guard["host_mem_total_mib"],
            "host_mem_used_peak_mib": guard["host_mem_used_peak_mib"],
            "host_mem_avail_min_mib": guard["min_mem_available_mib"],
            "container_mem_mib": container_mem_mib,
            "consumed_mem_gib": load_info["consumed_mem_gib"],
            "cudagraph_mem_gib": load_info["cudagraph_mem_gib"],
            "peak_activation_gib": load_info["peak_activation_gib"],
            "gpu_kv_cache_gib": load_info["gpu_kv_cache_gib"],
            "gpu_kv_cache_tokens": load_info["gpu_kv_cache_tokens"],
            "kv_cache_usage_peak_pct": round(max(kv_pct_samples), 3) if kv_pct_samples else None,
        },
        "bandwidth": estimate_c1_bandwidth(c1_results, spec_c1, settings),
    }

    c1_valid = [r for r in c1_results if not r.get("error")]
    c1_tps_list = [r["decode_tps"] for r in c1_valid]
    median_c1_decode_tps = round(statistics.median(c1_tps_list), 3) if len(c1_tps_list) == len(prompts) else 0.0
    c1_map = {r["prompt_id"]: r for r in c1_results}

    # Strip internal unix timestamps before recording clean per-request records
    clean_c1 = [{k: v for k, v in r.items() if k not in ("t_first_unix", "t_last_unix")} for r in c1_results]
    clean_c4_reqs = [{k: v for k, v in r.items() if k not in ("t_first_unix", "t_last_unix")} for r in c4["requests"]]
    clean_c8_reqs = [{k: v for k, v in r.items() if k not in ("t_first_unix", "t_last_unix")} for r in c8["requests"]]

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "iteration": args.iteration,
        "run_idx": args.run_idx,
        "settings": settings,
        "primary_median_c1_decode_tps": median_c1_decode_tps,
        "ttft_8k_s": c1_map["medium"].get("ttft_s"),
        "prefill_8k_tps": c1_map["medium"].get("prefill_tps"),
        "ttft_64k_s": c1_map["long"].get("ttft_s"),
        "prefill_64k_tps": c1_map["long"].get("prefill_tps"),
        "agg_c4_output_tps": c4["aggregate_output_tps"],
        "agg_c8_output_tps": c8["aggregate_output_tps"],
        "spec": spec_all,
        "spec_c1": spec_c1,
        "guard": guard,
        "telemetry": telemetry,
        "gpu_kv_cache_tokens": load_info["gpu_kv_cache_tokens"],
        "load_time_s": load_info["load_time_s"],
        "c1_requests": clean_c1,
        "c4": {k: v for k, v in c4.items() if k != "requests"},
        "c8": {k: v for k, v in c8.items() if k != "requests"},
        "c4_requests": clean_c4_reqs,
        "c8_requests": clean_c8_reqs,
    }

    bw = telemetry["bandwidth"]
    gdec = telemetry["gpu_c1_decode_only"]
    mem = telemetry["memory"]
    print(
        f"SUMMARY [{args.label} run {args.run_idx}]: primary={median_c1_decode_tps} tok/s | "
        f"8K ttft={record['ttft_8k_s']}s ({record['prefill_8k_tps']} t/s) | "
        f"64K ttft={record['ttft_64k_s']}s ({record['prefill_64k_tps']} t/s) | "
        f"c4={record['agg_c4_output_tps']} t/s | c8={record['agg_c8_output_tps']} t/s | "
        f"spec_c1_acc={spec_c1['acceptance_rate']} mean_len={spec_c1['mean_accepted_length']} | "
        f"gpu_dec_util={gdec.get('gpu_util_mean_pct')}% pwr={gdec.get('gpu_power_mean_w')}W clk={gdec.get('gpu_clock_mean_mhz')}MHz | "
        f"est_bw={bw.get('c1_est_weight_bw_gbs')}GB/s ({bw.get('c1_est_weight_bw_pct_peak')}%) eff_bw={bw.get('c1_effective_model_bw_gbs')}GB/s | "
        f"mem_used={mem['host_mem_used_peak_mib']}MiB avail_min={mem['host_mem_avail_min_mib']}MiB kv_peak={mem['kv_cache_usage_peak_pct']}% | "
        f"peak_c={guard['peak_temp_c']} trip={guard['guard_tripped']}"
    )

    if args.record:
        with (TUNE_DIR / "results.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    return record


async def mode_check20(client: httpx.AsyncClient, headers: dict[str, str], args):
    prompts = json.loads((TUNE_DIR / "prompts_check20.json").read_text(encoding="utf-8"))
    out = []
    for p in prompts:
        r = await stream_one(
            client,
            headers,
            p,
            max_tokens=CHECK20_MAX_TOKENS,
            cache_salt=f"check20-{args.label}-{p['id']}-{time.time_ns()}",
            collect_text=True,
        )
        out.append(
            {
                "id": p["id"],
                "content": r.get("content", ""),
                "reasoning": r.get("reasoning", ""),
                "tool_calls": r.get("tool_calls", []),
                "output_tokens": r.get("output_tokens", 0),
                "finish_reason": r.get("finish_reason"),
                "error": r.get("error"),
            }
        )

    baseline_path = TUNE_DIR / "baseline_check20.json"
    if args.save_baseline:
        baseline_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        errs = [x for x in out if x["error"]]
        print(f"CHECK20 saved baseline ({len(out)} prompts, errors={len(errs)}) -> {baseline_path}")
        return

    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    matches = 0
    mismatches = []
    for b, c in zip(base, out):
        same = (
            b["content"] == c["content"]
            and b["reasoning"] == c["reasoning"]
            and b["tool_calls"] == c["tool_calls"]
            and c["error"] is None
        )
        if same:
            matches += 1
        else:
            mismatches.append(
                {
                    "id": b["id"],
                    "error": c["error"],
                    "content_match": b["content"] == c["content"],
                    "reasoning_match": b["reasoning"] == c["reasoning"],
                    "tool_calls_match": b["tool_calls"] == c["tool_calls"],
                    "base_content_head": b["content"][:160],
                    "curr_content_head": c["content"][:160],
                }
            )
    result = {"label": args.label, "matches": matches, "total": len(base), "mismatches": mismatches}
    (TUNE_DIR / f"check20_{args.label}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"CHECK20 [{args.label}]: {matches}/{len(base)} exact matches")
    for mm in mismatches[:5]:
        print("  MISMATCH:", mm)


def extract_numeric_answer(text: str) -> str | None:
    if not text:
        return None
    m = re.findall(r"Final Answer:\s*\$?\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", text, flags=re.I)
    if m:
        return m[-1].replace(",", "").rstrip(".")
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        num = re.search(r"[-+]?[0-9,]+(?:\.[0-9]+)?", m[-1])
        if num:
            return num.group(0).replace(",", "")
    nums = re.findall(r"[-+]?[0-9,]+(?:\.[0-9]+)?", text)
    return nums[-1].replace(",", "") if nums else None


def numeric_equal(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return pred.strip() == gold.strip()


async def mode_graded50(client: httpx.AsyncClient, headers: dict[str, str], args):
    items = json.loads((TUNE_DIR / "prompts_graded50.json").read_text(encoding="utf-8"))
    sem = asyncio.Semaphore(4)

    async def eval_one(item):
        async with sem:
            r = await stream_one(
                client,
                headers,
                item,
                max_tokens=GRADED50_MAX_TOKENS,
                cache_salt=f"graded50-{args.label}-{item['id']}-{time.time_ns()}",
                collect_text=True,
            )
            pred = extract_numeric_answer(r.get("content", ""))
            ok = (r.get("error") is None) and numeric_equal(pred, item["gold"])
            return {
                "id": item["id"],
                "gold": item["gold"],
                "pred": pred,
                "correct": ok,
                "output_tokens": r.get("output_tokens", 0),
                "error": r.get("error"),
            }

    results = await asyncio.gather(*(eval_one(it) for it in items))
    correct = sum(1 for x in results if x["correct"])
    errors = sum(1 for x in results if x["error"])
    summary = {
        "label": args.label,
        "correct": correct,
        "total": len(items),
        "accuracy": round(correct / len(items), 4),
        "errors": errors,
        "items": results,
    }
    out_path = TUNE_DIR / f"graded50_{args.label}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"GRADED50 [{args.label}]: {correct}/{len(items)} ({summary['accuracy']*100:.1f}%, errors={errors})")


async def mode_sustained(client: httpx.AsyncClient, headers: dict[str, str], args):
    prompts = json.loads((TUNE_DIR / "prompts_bench.json").read_text(encoding="utf-8"))
    cycle = [p for p in prompts if p["id"] in ("short", "medium", "code")]
    duration_s = args.duration
    conc = args.sustained_concurrency
    gap_s = args.sustained_gap

    gpu_sampler = GpuTelemetrySampler(interval_ms=500)
    gpu_sampler.start()
    try:
        m_before = await fetch_metrics(client, headers)
        t_unix_start = time.time()
        t0 = time.perf_counter()
        deadline = t0 + duration_s

        per_req: list[dict] = []
        req_counter = 0

        async def worker(worker_id: int):
            nonlocal req_counter
            while time.perf_counter() < deadline:
                idx = req_counter
                req_counter += 1
                p = cycle[idx % len(cycle)]
                req_start = time.perf_counter() - t0
                r = await stream_one(
                    client,
                    headers,
                    p,
                    max_tokens=BENCH_MAX_TOKENS,
                    cache_salt=f"sust-{args.label}-{idx}-{time.time_ns()}",
                    collect_text=False,
                )
                req_end = time.perf_counter() - t0
                r["worker"] = worker_id
                r["rel_start_s"] = round(req_start, 2)
                r["rel_end_s"] = round(req_end, 2)
                r["minute_bucket"] = int(req_end // 60)
                per_req.append(r)
                if gap_s > 0 and time.perf_counter() < deadline:
                    await asyncio.sleep(gap_s)

        await asyncio.gather(*(worker(i) for i in range(conc)))
        elapsed = time.perf_counter() - t0
        t_unix_end = time.time()
        m_after = await fetch_metrics(client, headers)
    finally:
        gpu_sampler.stop()

    guard = read_guard_window(t_unix_start, t_unix_end)
    spec = extract_spec_deltas(m_before, m_after)
    gpu_all = gpu_sampler.summarize(t_unix_start, t_unix_end)
    gpu_first_min = gpu_sampler.summarize(t_unix_start, t_unix_start + 60.0)
    gpu_last_min = gpu_sampler.summarize(max(t_unix_start, t_unix_end - 60.0), t_unix_end)

    valid = [r for r in per_req if not r.get("error")]
    buckets: dict[int, list[dict]] = {}
    for r in valid:
        buckets.setdefault(r["minute_bucket"], []).append(r)

    per_minute = {}
    for b in sorted(buckets):
        rs = buckets[b]
        toks = sum(x["output_tokens"] for x in rs)
        dec_s = sum(x["decode_s"] for x in rs)
        per_minute[str(b)] = {
            "requests": len(rs),
            "output_tokens": toks,
            "decode_tps": round((toks - len(rs)) / dec_s, 3) if dec_s > 0 else 0.0,
            "throughput_tps": round(toks / 60.0, 3),
        }

    total_out = sum(x["output_tokens"] for x in valid)
    total_dec_s = sum(x["decode_s"] for x in valid)
    overall_dec_tps = round((total_out - len(valid)) / total_dec_s, 3) if total_dec_s > 0 else 0.0
    overall_wall_tps = round(total_out / elapsed, 3) if elapsed > 0 else 0.0
    first_min_dec_tps = per_minute.get("0", {}).get("decode_tps", 0.0)
    last_min_key = str(max(buckets)) if buckets else "0"
    last_min_dec_tps = per_minute.get(last_min_key, {}).get("decode_tps", 0.0)
    ratio = round(overall_dec_tps / first_min_dec_tps, 4) if first_min_dec_tps > 0 else None

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "duration_s": round(elapsed, 2),
        "concurrency": conc,
        "gap_s": gap_s,
        "completed_requests": len(valid),
        "errors": len(per_req) - len(valid),
        "total_output_tokens": total_out,
        "tokens_per_hour": round(total_out * (3600.0 / elapsed), 1) if elapsed > 0 else 0.0,
        "overall_wall_output_tps": overall_wall_tps,
        "overall_decode_tps": overall_dec_tps,
        "first_min_decode_tps": first_min_dec_tps,
        "last_min_decode_tps": last_min_dec_tps,
        "sustained_vs_first_min_ratio": ratio,
        "per_minute": per_minute,
        "spec": spec,
        "guard": guard,
        "gpu_all": gpu_all,
        "gpu_first_min": gpu_first_min,
        "gpu_last_min": gpu_last_min,
    }
    out_path = TUNE_DIR / f"sustained_{args.label}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"SUSTAINED [{args.label}] ({elapsed:.0f}s, c={conc}, gap={gap_s}s): "
        f"reqs={len(valid)} errs={summary['errors']} out_tok={total_out} "
        f"tok/hr={summary['tokens_per_hour']} wall_tps={overall_wall_tps} "
        f"dec_tps={overall_dec_tps} (min0={first_min_dec_tps}, min{last_min_key}={last_min_dec_tps}, ratio={ratio}) "
        f"gpu_util={gpu_all.get('gpu_util_mean_pct')}% clk={gpu_all.get('gpu_clock_mean_mhz')}MHz "
        f"(min0={gpu_first_min.get('gpu_clock_mean_mhz')}, last={gpu_last_min.get('gpu_clock_mean_mhz')}) "
        f"pwr={gpu_all.get('gpu_power_mean_w')}W peak_c={guard['peak_temp_c']} min_mem={guard['min_mem_available_mib']}MiB trip={guard['guard_tripped']}"
    )


async def main_async(args):
    api_key = load_api_key()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    async with httpx.AsyncClient(limits=limits) as client:
        if args.mode == "warmup":
            await mode_warmup(client, headers)
        elif args.mode == "bench":
            await mode_bench(client, headers, args)
        elif args.mode == "check20":
            await mode_check20(client, headers, args)
        elif args.mode == "graded50":
            await mode_graded50(client, headers, args)
        elif args.mode == "sustained":
            await mode_sustained(client, headers, args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["warmup", "bench", "check20", "graded50", "sustained"])
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--iteration", type=int, default=0)
    ap.add_argument("--run-idx", type=int, default=1)
    ap.add_argument("--settings-json", default="{}")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--duration", type=int, default=600)
    ap.add_argument("--sustained-concurrency", type=int, default=1)
    ap.add_argument("--sustained-gap", type=float, default=0.0)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
