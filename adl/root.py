"""The data root: the directory that holds data/, runs/, hf/ and venv/. Each machine sets its own."""
import os
from pathlib import Path


def data_root():
    """Path of $ADL_ROOT; stops with a message if it is not set."""
    if not os.environ.get("ADL_ROOT"):
        raise SystemExit("ADL_ROOT is not set: export ADL_ROOT=<directory that holds data/, runs/ and hf/>")
    return Path(os.environ["ADL_ROOT"])
