"""Stage centerlines: VeScan's stages 2-5 with VMTK, on the structure's 01_preprocessed.vtk.

    endpoints   [2] start point + one target per network leaf    02_endpoints.mrk.json*
    network     [3] the approximate network (for inspection)     03_network.vtk*, 03_network_curve.mrk.json*
    centerline  [4] vtkvmtkPolyDataCenterlines, branch split    04_voronoi.vtk, 04_centerline_branches_raw.vtk*,
                    and merge                                    04_branch_properties.csv*, 04_branch_curves.mrk.json*
    tree        [5] groups, roots, generations                  05_branch_tree.vtk, 05_branch_tree_topology.json,
    topology        topology JSON and markups                    05_branch_models/*, 05_bifurcation_points.mrk.json*,
                                                                 05_branch_tree_curves.mrk.json*
In final_export_<structure>/supporting_files/ (vescan_vmtk.paths.PipelinePaths); * = debug files,
only with pipeline.debug_files, in supporting_files/debug/ (step 3 is skipped without them).
The 05_ files are what the later stages read, in the same format as vescan_field's.
"""
from __future__ import annotations

import logging
import time

from . import centerline, endpoints, network, tree

logger = logging.getLogger(__name__)


def run(ctx, cfg) -> dict:
    """cfg: vescan_vmtk.config.CenterlinesConfig. Returns the summary's 'centerlines' block."""
    p = ctx.paths
    if not p.preprocessed.exists():
        logger.warning(f"centerlines skipped: missing {p.preprocessed.name} (stage surfaces)")
        return dict(skipped=p.preprocessed.name)

    t0 = time.time()
    points = endpoints.detect(p.preprocessed, cfg.endpoints)
    if p.debug:
        p.make_dirs()
        endpoints.write(p.endpoints, points)
    ctx.timings["endpoints"] = time.time() - t0
    logger.info(f"endpoints: start point + {len(points) - 1} targets")

    if p.debug:
        t0 = time.time()
        network.run(p, points, cfg.network)
        ctx.timings["network"] = time.time() - t0

    t0 = time.time()
    centerline.run(p, points, cfg.extraction)
    ctx.timings["centerline"] = time.time() - t0

    t0 = time.time()
    info = tree.run(p, cfg.tree, add_virtual_root=(ctx.structure == "veins" and cfg.tree.add_virtual_root_for_veins))
    ctx.timings["tree"] = time.time() - t0
    return dict(endpoints=len(points), **info)
