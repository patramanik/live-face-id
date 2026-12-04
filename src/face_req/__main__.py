"""CLI entry point for `python -m face_req`."""

from __future__ import annotations

import sys

from face_req.config import parse_args


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and launch the desktop or Web UI pipeline."""
    config = parse_args(argv)
    try:
        if config.web:
            from face_req.web.server import run_web_server

            run_web_server(config)
        else:
            from face_req.app import run_pipeline

            run_pipeline(config)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
