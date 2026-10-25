"""What produced a result: code version, package versions, hardware and command line.
Saved into every result.json so a number can always be traced to the exact code that made it.
Uses importlib.metadata, so it imports nothing heavy."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Dict, Optional

_PACKAGES = ("torch", "transformers", "datasets", "numpy", "pynvml", "nvidia-ml-py")


def _git(args, cwd: Path) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def code_version(repo_dir: Optional[Path] = None) -> Dict:
    """Commit hash and whether the working tree had uncommitted changes. 'unknown' outside a git checkout
    (for example a copy on the server): pass --code-version / set GV_CODE_VERSION there."""
    repo = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[2]
    commit = _git(["rev-parse", "HEAD"], repo)
    if commit is None:
        # Not a git checkout (a copy on the server): CODE_VERSION.txt, written before copying, says which code it is.
        f = repo / "CODE_VERSION.txt"
        txt = f.read_text().strip() if f.exists() else os.environ.get("GV_CODE_VERSION", "unknown")
        return {"commit": txt or "unknown", "dirty": None, "tag": "from CODE_VERSION.txt" if f.exists() else None}
    status = _git(["status", "--porcelain"], repo)
    return {"commit": commit, "dirty": bool(status), "tag": _git(["describe", "--tags", "--always"], repo)}


def package_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def collect(extra: Optional[Dict] = None, repo_dir: Optional[Path] = None) -> Dict:
    info = {"code": code_version(repo_dir), "packages": package_versions(), "python": sys.version.split()[0],
            "platform": platform.platform(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "argv": list(sys.argv)}
    if extra:
        info.update(extra)
    return info