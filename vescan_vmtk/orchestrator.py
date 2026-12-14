"""One patient: patient-level stages, then structures -> masks (generic) -> enabled stages.

The loop over patients (one or batch) is in vescan_vmtk/main.py (launched by main_vmtk.py). Each
stage in STAGES with stages.<name> = true can have:
    run_patient(pctx, cfg)   once per patient, before the structures (e.g. the lobes)
    run(ctx, cfg)            for each structure, after its masks are loaded
with cfg its pipeline.<name> section. Every output path comes from vescan_vmtk.paths. The
summaries go to <results>/patient_summary.json and final_export_<structure>/run_summary.json.
"""
from __future__ import annotations

import importlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vescan_vmtk import io, provenance
from vescan_vmtk import paths as pathsmod
from vescan_vmtk.config import RootConfig
from vescan_vmtk.lobes import lobe_mask_names
from vescan_vmtk.paths import PipelinePaths, SurfacePaths
from vescan_vmtk.volume import Geometry, load_mask_union

logger = logging.getLogger(__name__)

# run order; each name is vescan_vmtk.stages.<name>, stages.<name> and pipeline.<name>
STAGES = ["surfaces", "centerlines", "anatomy", "surface_labels", "clip"]


@dataclass
class PatientContext:
    """What the stages receive at patient level."""
    patient: str
    patient_dir: Path
    results_dir: Path
    surfaces: SurfacePaths               # batch.surfaces_root_dir[/<patient>]
    lobes: dict                          # enabled lobe -> mask name
    timings: dict = field(default_factory=dict)


@dataclass
class StructureContext:
    """What the stages receive for one structure of a patient."""
    patient: str
    structure: str
    classes: list                        # mask names whose union is the structure
    patient_dir: Path
    results_dir: Path                    # <results>/
    surfaces: SurfacePaths               # patient-level surfaces (lobes, fissures, raw surfaces)
    paths: PipelinePaths                 # <results>/final_export_<structure>/
    mask: np.ndarray                     # union of the structure's masks, full CT (z,y,x)
    ct_geom: Geometry                    # CT geometry
    lobes: dict                          # enabled lobe -> mask name
    timings: dict = field(default_factory=dict)


def _enabled_stages(cfg: RootConfig):
    for name in STAGES:
        if getattr(cfg.pipeline.stages, name):
            yield name, importlib.import_module(f"vescan_vmtk.stages.{name}"), getattr(cfg.pipeline, name)


def run_patient(cfg: RootConfig, patient: str, patient_dir: Path, surfaces_dir: Path, results_dir: Path,
                structures: dict):
    """Patient-level stages, then every structure (`structures`: structure -> mask names)."""
    lcfg = cfg.pipeline.lobes
    surfaces = SurfacePaths(surfaces_dir)
    lobes = lobe_mask_names(lcfg.enabled, lcfg.names)
    pctx = PatientContext(patient=patient, patient_dir=patient_dir, results_dir=results_dir,
                          surfaces=surfaces, lobes=lobes)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(pipeline="vmtk", patient=patient, patient_dir=str(patient_dir),
                   surfaces_dir=str(surfaces_dir))
    for name, stage, scfg in _enabled_stages(cfg):
        if hasattr(stage, "run_patient"):
            logger.info(f"[{patient}] {name}")
            summary[name] = stage.run_patient(pctx, scfg)
    summary["software"] = provenance.software()
    summary["timings_s"] = pctx.timings
    io.write_json(pathsmod.patient_summary(results_dir), summary)

    for structure, classes in structures.items():
        run_structure(cfg, patient, patient_dir, surfaces, results_dir, lobes, structure, classes)


def run_structure(cfg: RootConfig, patient: str, patient_dir: Path, surfaces: SurfacePaths,
                  results_dir: Path, lobes: dict, structure: str, classes: list):
    """Masks, then the enabled stages, then the summary."""
    logger.info(f"[{patient} / {structure}] masks {' + '.join(classes)}")
    t_all = time.time()
    t0 = time.time()
    ct_geom, mask = load_mask_union(patient_dir, classes)
    paths = PipelinePaths(pathsmod.final_export_dir(results_dir, structure), debug=cfg.pipeline.debug_files)
    paths.make_dirs()
    ctx = StructureContext(patient=patient, structure=structure, classes=classes, patient_dir=patient_dir,
                           results_dir=results_dir, surfaces=surfaces, paths=paths, mask=mask,
                           ct_geom=ct_geom, lobes=lobes, timings={"load_masks": time.time() - t0})

    summary = dict(pipeline="vmtk", patient=patient, structure=structure, masks=classes)
    for name, stage, scfg in _enabled_stages(cfg):
        if hasattr(stage, "run"):
            summary[name] = stage.run(ctx, scfg)

    ctx.timings["total"] = time.time() - t_all
    summary["software"] = provenance.software()
    summary["timings_s"] = ctx.timings
    io.write_json(paths.summary, summary)
    logger.info(f"{ctx.timings['total']:.1f} s -> {paths.output_dir}/")
