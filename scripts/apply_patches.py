#!/usr/bin/env python3
"""Extract the four upstream Qwen4 vLLM files from the local Docker image, apply patches/,
verify Python syntax with ast.parse(), and write patched/ ready for serve-vllm.sh.

Usage:
    ./scripts/apply_patches.py [--image vllm/vllm-openai:nightly] [--out-dir patched]
"""
import argparse
import ast
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FILES = [
    ("model.py", "model.patch", "models/qwen4_exp/nvidia/model.py"),
    ("hyperconnection.py", "hyperconnection.patch", "models/qwen4_exp/nvidia/hyperconnection.py"),
    ("mtp.py", "mtp.patch", "models/qwen4_exp/nvidia/mtp.py"),
    ("mxfp4.py", "online_mxfp4.patch", "model_executor/layers/quantization/online/mxfp4.py"),
]


def run(cmd: list[str], cwd: Path | None = None) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}")
    return r.stdout


def detect_vllm_site(image: str) -> str:
    out = run(
        [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "python3",
            image,
            "-c",
            "import os, vllm; print(os.path.dirname(vllm.__file__))",
        ]
    ).strip()
    if not out:
        raise RuntimeError(f"Could not detect vllm site-packages directory in {image}")
    return out.splitlines()[-1].strip()


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Extract and patch vLLM Qwen4 overlays from a Docker image.")
    ap.add_argument("--image", default="vllm/vllm-openai:nightly", help="Docker image to extract upstream files from")
    ap.add_argument("--out-dir", default=str(repo_root / "patched"), help="Output directory for patched .py files")
    ap.add_argument("--patches-dir", default=str(repo_root / "patches"), help="Directory containing *.patch files")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    patches_dir = Path(args.patches_dir).resolve()
    orig_dir = out_dir / "orig"
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Inspecting image {args.image} ...")
    vllm_site = detect_vllm_site(args.image)
    print(f"Detected vLLM package path: {vllm_site}")

    # Create a stopped container purely to `docker cp` the 4 upstream files cleanly.
    cid = run(["docker", "create", args.image]).strip()
    try:
        for fname, _, rel in FILES:
            src = f"{cid}:{vllm_site}/{rel}"
            dst = orig_dir / fname
            run(["docker", "cp", src, str(dst)])
            print(f"  extracted {rel} -> {dst.relative_to(repo_root) if dst.is_relative_to(repo_root) else dst}")
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for fname, patch_name, rel in FILES:
            patch_path = patches_dir / patch_name
            if not patch_path.is_file():
                raise FileNotFoundError(f"Missing patch file: {patch_path}")
            target = work / "vllm" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(orig_dir / fname, target)

            try:
                run(["patch", "-p1", "--forward", "--batch", "-i", str(patch_path)], cwd=work)
            except RuntimeError as exc:
                print(
                    f"\nERROR applying {patch_name} to {args.image} ({rel}).\n"
                    f"These patches were built against vllm/vllm-openai:nightly "
                    f"(0.35.0rc1.dev1031+g5443de9e9, 2026-12-15).\n"
                    f"If upstream vLLM has moved past this commit, inspect the rejected hunk "
                    f"and port the change onto {orig_dir / fname}.\n\n{exc}",
                    file=sys.stderr,
                )
                sys.exit(1)

            patched_text = target.read_text(encoding="utf-8")
            ast.parse(patched_text, filename=fname)
            shutil.copy2(target, out_dir / fname)
            print(f"  patched + AST-verified {fname} ({patch_name})")

    (out_dir / ".vllm_site").write_text(vllm_site + "\n", encoding="utf-8")
    print(f"\nDone. Patched files written to {out_dir}. Launch with ./serve-vllm.sh")


if __name__ == "__main__":
    main()
