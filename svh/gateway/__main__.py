"""Start the gateway: `python -m svh.gateway [--port 8787] [--host 127.0.0.1]`.

Upstream: SVH_LOCAL_OPENAI_BASE / SVH_LOCAL_MODELS; settings: SVH_CONFIG. Loopback clients only; use an SSH tunnel.
"""
from __future__ import annotations

import argparse


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the svh model gateway.")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--log-level", default="warning")
    args = ap.parse_args()
    import uvicorn
    uvicorn.run("svh.gateway.app:app", host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
