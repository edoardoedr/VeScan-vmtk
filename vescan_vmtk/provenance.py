"""Which code made a run: version, source and commit of the packages it imports (NEXT.md 8.4).

    software()    {"python": ..., "packages": {name: {version, source, commit, dirty}}}, once per process

Written into patient_summary.json and every run_summary.json, so a run can be traced to the exact
code later (thalweg.__version__ alone does not change between commits). For each package:
  version   the installed distribution's version (importlib.metadata), else the module's __version__
  source    the pip install URL (PEP 610 direct_url.json: archive or git URL), or the folder of an
            editable / path install
  commit    the git commit: from the install record (vcs_info, or the hash in an archive URL), or
            `git rev-parse HEAD` in the module's folder when it is a git checkout
  tag       the tag or branch asked at install (git+...@v0.3.10, or an archive of refs/tags/...)
  dirty     true if that checkout has uncommitted changes to tracked files
Any field that cannot be found is left out; nothing here may make a run fail.

    python -m vescan_vmtk.provenance      prints the block for the current environment
"""
from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from functools import lru_cache
from importlib import metadata
from pathlib import Path

# module -> distribution name; the first is this package
PACKAGES = {"vescan_vmtk": "vescan-vmtk", "vtk": "vtk", "vmtk": "vmtk", "numpy": "numpy", "scipy": "scipy",
            "SimpleITK": "SimpleITK"}


def _git(folder: Path, *args) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _checkout(folder: Path) -> dict:
    commit = _git(folder, "rev-parse", "HEAD")
    if not commit:
        return {}
    return {"commit": commit, "dirty": bool(_git(folder, "status", "--porcelain", "--untracked-files=no", "."))}


def _package(module: str, dist: str) -> dict | None:
    try:
        mod = importlib.import_module(module)
    except Exception:                                      # noqa: BLE001 (not installed, or broken)
        return None
    info = {}
    try:
        d = metadata.distribution(dist)
        info["version"] = d.version
        direct = json.loads(d.read_text("direct_url.json") or "null")
    except (metadata.PackageNotFoundError, ValueError):
        d, direct = None, None
        if getattr(mod, "__version__", None):
            info["version"] = str(mod.__version__)
    file = getattr(mod, "__file__", None)
    folder = Path(file).parent if file else None
    # local = the code is a folder outside site-packages (a checkout, an editable install, or on the
    # path): its commit says what ran. An installed copy is described by its install record instead.
    local = bool(folder) and not ({"site-packages", "dist-packages"} & set(folder.parts))
    editable = bool(direct and direct.get("dir_info", {}).get("editable"))
    if local:
        info["source"] = str(folder)
        if not editable:
            info.pop("version", None)                      # metadata found elsewhere (e.g. an old egg-info)
        info.update(_checkout(folder))
    elif direct and not direct.get("url", "").startswith("file://"):
        url = info["source"] = direct["url"]
        vcs = direct.get("vcs_info", {})
        m = re.search(r"/archive/([0-9a-f]{7,40})\.(zip|tar\.gz)$", url)
        tag = re.search(r"/archive/refs/tags/(.+?)\.(zip|tar\.gz)$", url)
        if vcs.get("commit_id"):
            info["commit"] = vcs["commit_id"]
        elif m:
            info["commit"] = m.group(1)
        if vcs.get("requested_revision") or tag:
            info["tag"] = vcs.get("requested_revision") or tag.group(1)
    if not info:
        if folder is None:
            return None                                    # a bare folder on the path (namespace package)
        info["source"] = str(folder)                       # installed without metadata (e.g. a local build)
    return info


@lru_cache(maxsize=1)
def software() -> dict:
    out = {"python": sys.version.split()[0], "packages": {}}
    for module, dist in PACKAGES.items():
        try:
            info = _package(module, dist)
        except Exception:                                  # noqa: BLE001
            info = None
        if info is not None:
            out["packages"][dist] = info
    return out


if __name__ == "__main__":
    print(json.dumps(software(), indent=2))
