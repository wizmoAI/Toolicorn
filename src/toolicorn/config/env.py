"""The environment: the variables Toolicorn reads (the only module that reads them) and the folders derived from them.

TOOLICORN_HOME        folder for generated files (default ~/.cache/toolicorn, also on Windows)

Generated files go to $TOOLICORN_HOME, never into the working directory.
"""

import os
import uuid
from datetime import datetime
from pathlib import Path

HOME_VARIABLE = "TOOLICORN_HOME"
DEFAULT_HOME = "~/.cache/toolicorn"


def toolicorn_home() -> Path:
    """The folder for generated files: $TOOLICORN_HOME, or ~/.cache/toolicorn."""
    return Path(os.environ.get(HOME_VARIABLE) or DEFAULT_HOME).expanduser()


def run_dir() -> Path:
    """A new, unused folder name for a training run: $TOOLICORN_HOME/runs/<timestamp>-<random>.

    The folder is not created here; the caller creates it (with exist_ok=False).
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return toolicorn_home() / "runs" / f"{stamp}-{uuid.uuid4().hex[:6]}"


def report_dir(router: str, router_dir: Path, *, is_local: bool) -> Path:
    """Where reports about a router are written.

    A local router folder holds its own reports. A router from the Hub lives in the read-only Hugging Face cache,
    so its reports go to $TOOLICORN_HOME/reports/<owner>--<name>.

    Args:
        router: the router as the user gave it (folder or repo id).
        router_dir: the resolved folder.
        is_local: whether `router` is a local folder.

    Returns:
        The folder for the router's reports (not created).
    """
    if is_local:
        return router_dir
    return toolicorn_home() / "reports" / router.replace("/", "--")
