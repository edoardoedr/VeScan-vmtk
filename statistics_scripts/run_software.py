"""The code behind the runs an extraction reads, for its .run.json (NEXT.md 8.4).

The pipelines write a "software" block (vescan_*/provenance.py: versions and commits of vescan,
thalweg, rankfield, vtk, ...) into every <results>/<patient>/patient_summary.json. Here the blocks
of one results root are collected and grouped, so a .run.json says which code made its inputs and
whether all patients were made by the same code:

    of_root(root)     {"patients": n, "without_record": k, "versions": [{"patients": m, "python": ..,
                       "packages": {...}}, ...]}   (runs older than 2026-12-14 have no record: k = n)
    of_inputs(x)      the same structure as x (dicts / lists of folders), each folder replaced by of_root
"""
from __future__ import annotations

import json
from pathlib import Path


def of_root(root) -> dict:
    root = Path(root)
    groups, without, n = {}, 0, 0
    for summary in sorted(root.glob("*/patient_summary.json")):
        n += 1
        try:
            sw = json.loads(summary.read_text()).get("software")
        except (OSError, ValueError):
            sw = None
        if not sw:
            without += 1
            continue
        key = json.dumps(sw, sort_keys=True)
        groups.setdefault(key, [sw, 0])[1] += 1
    versions = [dict(patients=count, **sw) for sw, count in sorted(groups.values(), key=lambda g: -g[1])]
    return dict(patients=n, without_record=without, versions=versions)


def of_inputs(inputs):
    if isinstance(inputs, dict):
        return {k: of_inputs(v) for k, v in inputs.items()}
    if isinstance(inputs, (list, tuple)):
        return [of_inputs(v) for v in inputs]
    if isinstance(inputs, (str, Path)) and Path(inputs).is_dir():
        return of_root(inputs)
    return None
