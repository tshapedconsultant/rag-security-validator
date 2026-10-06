"""Start the Streamlit demo on ``$PORT`` or 8501.

Render, Fly.io and Cloud Run inject ``PORT`` and route to that port.
A fixed 8501 listener never becomes healthy on those hosts.
"""

from __future__ import annotations

import os
import sys


def main() -> None:
    """Replace this process with Streamlit, bound to the platform port."""
    port = os.environ.get("PORT", "8501")
    os.execvp(
        sys.executable,
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "demo_app.py",
            "--server.port",
            port,
            "--server.address",
            "0.0.0.0",
            "--server.headless",
            "true",
        ],
    )


if __name__ == "__main__":
    main()
