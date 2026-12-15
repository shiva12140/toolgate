"""Allow invoking ToolGate CLI via ``python -m toolgate``."""

from __future__ import annotations

from toolgate.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
