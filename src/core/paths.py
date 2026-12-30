"""Input and output locations.

Set RW_DATA to the folder that holds one subfolder per participant (P01 ... P16)
and RW_OUT to the folder where results are written. Both default to folders
inside the repository.
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.environ.get("RW_DATA", os.path.join(ROOT, "data"))
OUT_DIR = os.environ.get("RW_OUT", os.path.join(ROOT, "outputs"))


def out_dir(*parts):
    """Folder under OUT_DIR, created if missing."""
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def out_file(*parts):
    """File path under OUT_DIR; its folder is created if missing."""
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
