"""Phase-aware launcher for the local llama.cpp (llama-server) endpoint.

Builds the llama-server argv from .env + --phase, prints the exact command,
then shells out. See plans/local-llamacpp-endpoint.md.

Usage:
    uv run python scripts/serve_llamacpp.py --phase baseline
    uv run python scripts/serve_llamacpp.py --phase mtp
    uv run python scripts/serve_llamacpp.py --phase baseline --dry-run
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class ServeConfig:
    bin_path: str
    repo_id: str
    quant: str
    host: str
    port: int
    ngl: int
    flash_attn: bool
    ctx_total: int
    parallel: int
    kv_type: str
    threads: int
    jinja: bool
    reasoning: str = "off"

    @classmethod
    def from_env(cls) -> "ServeConfig":
        load_dotenv()
        return cls(
            bin_path=os.environ.get("LLAMA_SERVER_BIN", "llama-server"),
            repo_id=os.environ.get("LLAMA_REPO_ID", "unsloth/gemma-4-E2B-it-qat-GGUF"),
            quant=os.environ.get("LLAMA_QUANT", "UD-Q4_K_XL"),
            host=os.environ.get("LLAMA_HOST", "127.0.0.1"),
            port=int(os.environ.get("LLAMA_PORT", "8080")),
            ngl=int(os.environ.get("LLAMA_NGL", "999")),
            flash_attn=os.environ.get("LLAMA_FLASH_ATTN", "1") == "1",
            ctx_total=int(os.environ.get("LLAMA_CTX_TOTAL", "32768")),
            parallel=int(os.environ.get("LLAMA_PARALLEL", "2")),
            kv_type=os.environ.get("LLAMA_KV_TYPE", "q8_0"),
            threads=int(os.environ.get("LLAMA_THREADS", "4")),
            jinja=os.environ.get("LLAMA_JINJA", "1") == "1",
            reasoning=os.environ.get("LLAMA_REASONING", "off"),
        )


def build_argv(phase: str, cfg: ServeConfig) -> list[str]:
    if phase not in ("baseline", "mtp"):
        raise ValueError(f"unknown phase: {phase!r} (expected 'baseline' or 'mtp')")
    argv: list[str] = [
        cfg.bin_path,
        "-hf", f"{cfg.repo_id}:{cfg.quant}",
        "-ngl", str(cfg.ngl),
        "-fa", "on" if cfg.flash_attn else "off",
        "-c", str(cfg.ctx_total),
        "--parallel", str(cfg.parallel),
        "--cache-type-k", cfg.kv_type,
        "--cache-type-v", cfg.kv_type,
        "--host", cfg.host,
        "--port", str(cfg.port),
        "-t", str(cfg.threads),
        "--reasoning", cfg.reasoning,
    ]
    if cfg.jinja:
        argv.append("--jinja")
    if phase == "mtp":
        argv += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]
    return argv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["baseline", "mtp"], required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the exact command and exit without running it")
    args = ap.parse_args()

    cfg = ServeConfig.from_env()
    argv = build_argv(args.phase, cfg)
    pretty = " ".join(shlex.quote(a) for a in argv)
    print(f"[serve_llamacpp] phase={args.phase}\n[serve_llamacpp] running:\n  {pretty}", flush=True)
    if args.dry_run:
        return 0
    try:
        proc = subprocess.run(argv)
        return proc.returncode
    except FileNotFoundError:
        print(f"[serve_llamacpp] binary not found: {cfg.bin_path!r} "
              f"(set LLAMA_SERVER_BIN in .env)", file=sys.stderr)
        return 127


if __name__ == "__main__":
    raise SystemExit(main())
