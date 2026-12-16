#!/bin/bash
# Cool-down + reload wrapper around ./serve-vllm.sh that records load wall time,
# load-phase peak ACPI temperature, minimum MemAvailable, and GPU KV cache size
# into benchmarks/last_load.json.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
BENCH_DIR=${BENCH_DIR:-$REPO_DIR/benchmarks}
CONTAINER_NAME=${CONTAINER_NAME:-qwen4-vllm}
mkdir -p "$BENCH_DIR"

# Cool-down guard before CUDA graph capture: stop previous container first, then wait up to 45s for board < 65 C
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
for _ in $(seq 1 15); do
  hot=$(python3 -c 'import glob; ts=[int(open(p).read())/1000 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]; print(int(max(ts)) if ts else 0)')
  [ "$hot" -lt 65 ] && break
  sleep 3
done

t_start=$(python3 -c 'import time; print(f"{time.time():.3f}")')
"$REPO_DIR/serve-vllm.sh" "$@"
t_end=$(python3 -c 'import time; print(f"{time.time():.3f}")')

python3 - "$t_start" "$t_end" "$REPO_DIR" "$BENCH_DIR" "$@" <<'PY'
import csv, json, re, sys
from pathlib import Path

t_start = float(sys.argv[1])
t_end = float(sys.argv[2])
repo_dir = Path(sys.argv[3])
bench_dir = Path(sys.argv[4])
args = sys.argv[5:]

load_time_s = round(t_end - t_start, 2)
kv_tokens = None
log_path = repo_dir / "vllm-load.log"
if log_path.exists():
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", txt)
    if m:
        kv_tokens = int(m.group(1).replace(",", ""))

peak_c = None
min_mem = None
csv_path = repo_dir / "guard-host.csv"
if csv_path.exists():
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 3 or row[0] == "unix_s":
                continue
            try:
                ts, hc, mm = float(row[0]), float(row[1]), int(float(row[2]))
            except ValueError:
                continue
            if t_start <= ts <= t_end:
                if peak_c is None or hc > peak_c:
                    peak_c = hc
                if min_mem is None or mm < min_mem:
                    min_mem = mm

out = {
    "load_start_unix": t_start,
    "load_end_unix": t_end,
    "load_time_s": load_time_s,
    "gpu_kv_cache_tokens": kv_tokens,
    "load_peak_temp_c": peak_c,
    "load_min_mem_available_mib": min_mem,
    "cli_args": args,
}
(bench_dir / "last_load.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("LOAD_META:", json.dumps(out))
PY
