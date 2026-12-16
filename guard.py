#!/usr/bin/env python3
"""Host thermal & MemAvailable safety watchdog for unified-memory DGX Spark containers.

Usage:
    guard.py <container> <csv> <trip_file> [interval_s=1] [floor_mib=8192] [max_c_file]

Writes unix_s,hottest_c,mem_available_mib every interval and executes `docker kill <container>`
once, writing <trip_file>, if any Linux ACPI thermal zone exceeds the heat limit or MemAvailable
drops below floor_mib. Re-reads max_c_file on every sample (valid range 80-98 C, fallback 92 C).
"""
import glob
import subprocess
import sys
import time

DEFAULT_MAX_C = 92.0
MIN_ALLOWED_C, MAX_ALLOWED_C = 80.0, 98.0


def read_max_c(path):
    """Returns (limit, None) for a valid file, or (DEFAULT_MAX_C, reason) when unusable."""
    if path is None:
        return DEFAULT_MAX_C, None
    try:
        with open(path, encoding="utf-8") as f:
            value = float(f.read().strip())
    except (OSError, ValueError) as exc:
        return DEFAULT_MAX_C, f"unreadable ({exc.__class__.__name__})"
    if not MIN_ALLOWED_C <= value <= MAX_ALLOWED_C:
        return DEFAULT_MAX_C, f"{value} outside {MIN_ALLOWED_C:.0f}-{MAX_ALLOWED_C:.0f}"
    return value, None


def hottest():
    temps = []
    for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            with open(p, encoding="utf-8") as f:
                temps.append(int(f.read()) / 1000.0)
        except (OSError, ValueError):
            continue
    return max(temps) if temps else 0.0


def mem():
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    raise RuntimeError("no MemAvailable line in /proc/meminfo")


def log(msg):
    print(f"{time.strftime('%T')} {msg}", flush=True)


def main():
    if len(sys.argv) < 4:
        sys.exit("Usage: guard.py <container> <csv> <trip_file> [interval_s] [floor_mib] [max_c_file]")
    name, csv_path, trip = sys.argv[1:4]
    interval = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    floor = int(sys.argv[5]) if len(sys.argv) > 5 else 8192
    max_c_file = sys.argv[6] if len(sys.argv) > 6 else None
    limit, problem = read_max_c(max_c_file)
    if problem:
        sys.exit(f"refusing to start: max_c file {max_c_file} is {problem}")
    log(f"guard start: container={name} interval={interval}s floor={floor}MiB max_c={limit} file={max_c_file}")
    tripped, last_problem = False, None
    with open(csv_path, "a", buffering=1, encoding="utf-8") as f:
        f.write("unix_s,hottest_c,mem_available_mib\n")
        while True:
            new_limit, problem = read_max_c(max_c_file)
            if problem != last_problem:
                log(f"max_c file {problem}; using {DEFAULT_MAX_C}" if problem else "max_c file readable again")
                last_problem = problem
            if new_limit != limit:
                log(f"max_c {limit} -> {new_limit}")
                limit = new_limit
            h, m = hottest(), mem()
            f.write(f"{time.time():.1f},{h:.1f},{m}\n")
            if not tripped and (h > limit or m < floor):
                r = subprocess.run(["docker", "kill", name], capture_output=True, text=True)
                with open(trip, "w", encoding="utf-8") as t:
                    t.write(
                        f"{time.time():.1f} hottest_c={h} max_c={limit} mem_available_mib={m} "
                        f"floor_mib={floor} docker kill {name}: rc={r.returncode}\n"
                    )
                log(f"TRIPPED: hottest {h} C (max {limit}), MemAvailable {m} MiB (floor {floor})")
                tripped = True
            time.sleep(interval)


if __name__ == "__main__":
    main()
