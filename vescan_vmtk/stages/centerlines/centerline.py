"""[VeScan stage 4] Centerlines with vtkvmtkPolyDataCenterlines, branch split and the 04_ files.
From vescan/stages/centerline.py (Slicer's ExtractCenterlineLogic.extractCenterline +
createCurveTreeFromCenterline), same filters and parameters, so the files are identical.

  1. the surface is capped (vtkvmtkCapPolyData) and the Delaunay tessellation is built here as
     the filter would build it (normals with AutoOrientNormals, vtkDelaunay3D,
     vtkvmtkInternalTetrahedraExtractor), then the tetrahedra whose circumcentre is OUTSIDE the
     surface are removed: each would put a Voronoi vertex outside the vessel for the tracer to
     wander into (on the surface that motivated it, 0.85 % of the tetrahedra, Voronoi maximum
     radius 365 mm -> 18.5 mm). The point ids stay the surface's: the seeds refer to them;
  2. if the filter would orient the normals inward (replayed signed volume < 0; it recomputes
     them itself, and AutoOrientNormals is unreliable on non-manifold meshes), FlipNormals is
     set: otherwise the inside/outside selection inverts and the centerline leaves the patient;
  3. vtkvmtkPolyDataCenterlines with cost 1/R from the start point to every target. A single
     pathological target can make the whole run return 0 points: the targets are then bisected
     to find it, and the run is repeated without it;
  4. a centerline more than max_outside_fraction outside the surface is rejected (healthy runs:
     0.2-4.3 %), and saved as 04_centerline_FAILED_debug.vtk, as is an empty one;
  5. vtkvmtkCenterlineBranchExtractor (the slow step, 15-20 min on a dense tree) splits it into
     GroupIds/CenterlineIds/TractIds/Blanking tracts; saved as 05_branch_tree.vtk for the tree
     step, which reads it back (as VeScan does) and overwrites it with the final tree;
  6. vtkvmtkMergeCenterlines resamples and merges the split: 04_centerline_branches_raw.vtk,
     the per-branch properties (04_branch_properties.csv, vtkvmtkCenterlineBranchGeometry) and
     one curve per branch (04_branch_curves.mrk.json, Slicer's CenterlineCurve tree walk).
"""
from __future__ import annotations

import csv
import json
import logging
import time

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtkIdTypeArray, vtk_to_numpy

from vescan_vmtk.surface import cell_point_ids, load_surface, points_inside, save_surface

from .topology import curve_markups

logger = logging.getLogger(__name__)

RADIUS, BLANKING, GROUP_IDS, CENTERLINE_IDS, TRACT_IDS = "Radius", "Blanking", "GroupIds", "CenterlineIds", "TractIds"
OUTSIDE_SAMPLE_SIZE = 5000
ENCLOSED_TOLERANCE = 1e-4          # vtkSelectEnclosedPoints' default, which VeScan uses
NEIGHBOUR_TOLERANCE = 1e-3          # mm: merged cells meet at the same position, not the same id


def _cg():
    from vmtk import vtkvmtkComputationalGeometryPython
    return vtkvmtkComputationalGeometryPython


def _signed_volume(poly):
    """Volume enclosed by the triangles of `poly`, signed by their winding (> 0 outward)."""
    polys = poly.GetPolys()
    offsets, conn = vtk_to_numpy(polys.GetOffsetsArray()), vtk_to_numpy(polys.GetConnectivityArray())
    tri = np.flatnonzero(np.diff(offsets) == 3)
    ids = conn[offsets[tri][:, None] + np.arange(3)]
    p = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
    a, b, c = p[ids[:, 0]], p[ids[:, 1]], p[ids[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _oriented_normals(capped, flip):
    """The normals vtkvmtkPolyDataCenterlines computes for itself."""
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(capped)
    normals.SplittingOff()
    normals.AutoOrientNormalsOn()
    normals.SetFlipNormals(1 if flip else 0)
    normals.ComputePointNormalsOn()
    normals.ConsistencyOn()
    normals.Update()
    return normals.GetOutput()


def interior_tessellation(capped, flip, delaunay_tolerance):
    """The filter's own Delaunay tessellation, without the tetrahedra whose circumcentre lies
    outside the surface; every point is kept (the seeds are point ids)."""
    oriented = _oriented_normals(capped, flip)
    delaunay = vtk.vtkDelaunay3D()
    delaunay.CreateDefaultLocator()
    delaunay.SetInputData(oriented)
    delaunay.SetTolerance(delaunay_tolerance)
    interior = _cg().vtkvmtkInternalTetrahedraExtractor()
    interior.SetInputConnection(delaunay.GetOutputPort())
    interior.SetOutwardNormalsArrayName(oriented.GetPointData().GetNormals().GetName())
    interior.Update()
    tess = interior.GetOutput()

    n = tess.GetNumberOfCells()
    centres = vtk.vtkPoints()
    centres.SetNumberOfPoints(n)
    centre, ids = [0.0, 0.0, 0.0], vtk.vtkIdList()
    for c in range(n):                       # vtkTetra.Circumsphere: the Voronoi vertex, exactly
        tess.GetCellPoints(c, ids)
        vtk.vtkTetra.Circumsphere(*(tess.GetPoint(ids.GetId(k)) for k in range(4)), centre)
        centres.SetPoint(c, centre)
    inside = points_inside(capped, vtk_to_numpy(centres.GetData()).astype(float), ENCLOSED_TOLERANCE)

    conn = vtk_to_numpy(tess.GetCells().GetConnectivityArray()).reshape(n, 4)[inside]
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 4 * len(conn) + 1, 4, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(conn, dtype=np.int64).ravel(), deep=True))
    filtered = vtk.vtkUnstructuredGrid()
    filtered.SetPoints(tess.GetPoints())
    filtered.GetPointData().ShallowCopy(tess.GetPointData())
    filtered.SetCells(vtk.VTK_TETRA, cells)
    if n - len(conn):
        logger.info(f"dropped {n - len(conn)} of {n} Delaunay tetrahedra ({100 * (n - len(conn)) / n:.2f} %) "
                    f"with the circumcentre outside the surface")
    return filtered


def _centerline_filter(tube, source_ids, target_ids, cfg, flip, tessellation):
    sources, targets = vtk.vtkIdList(), vtk.vtkIdList()
    for i in source_ids:
        sources.InsertNextId(i)
    for i in target_ids:
        targets.InsertNextId(i)
    f = _cg().vtkvmtkPolyDataCenterlines()
    f.SetInputData(tube)
    f.SetSourceSeedIds(sources)
    f.SetTargetSeedIds(targets)
    f.SetRadiusArrayName(RADIUS)
    f.SetCostFunction("1/R")
    f.SetFlipNormals(bool(flip))
    f.GenerateDelaunayTessellationOff()
    f.SetDelaunayTessellation(tessellation)
    f.SetAppendEndPointsToCenterlines(0)
    f.SetSimplifyVoronoi(cfg.simplify_voronoi)
    f.SetCenterlineResampling(1 if cfg.resample_before_split else 0)
    f.SetResamplingStepLength(cfg.resample_before_split or cfg.curve_sampling_distance)
    f.Update()
    return f


def _pathological_targets(run, targets):
    """The targets that alone make the run return 0 points (bisection)."""
    if len(targets) == 1:
        return list(targets)
    bad = []
    for half in (targets[:len(targets) // 2], targets[len(targets) // 2:]):
        if run(half).GetOutput().GetNumberOfPoints() == 0:
            bad += _pathological_targets(run, half)
    return bad


def extract(surface, endpoints_lps, cfg):
    """(centerline, Voronoi diagram, capped surface). endpoints_lps[0] is the source."""
    capper = _cg().vtkvmtkCapPolyData()
    capper.SetInputData(surface)
    capper.SetDisplacement(0.0)
    capper.SetInPlaneDisplacement(0.0)
    capper.Update()
    tube = capper.GetOutput()

    volume = _signed_volume(_oriented_normals(tube, False))
    flip = volume < 0.0
    if flip:
        logger.warning(f"the filter would orient the normals inward (signed volume {volume:.1f} mm3): FlipNormals on")
    t0 = time.time()
    tessellation = interior_tessellation(tube, flip, cfg.delaunay_tolerance)
    logger.info(f"interior tessellation: {time.time() - t0:.1f} s")

    locator = vtk.vtkPointLocator()
    locator.SetDataSet(tube)
    locator.BuildLocator()
    seeds = [locator.FindClosestPoint(p) for p in endpoints_lps]
    source, targets = seeds[:1], seeds[1:]

    def run(target_ids):
        return _centerline_filter(tube, source, target_ids, cfg, flip, tessellation)

    t0 = time.time()
    f = run(targets)
    if f.GetOutput().GetNumberOfPoints() == 0 and len(targets) > 1:
        logger.warning(f"0 points with all {len(targets)} targets: bisecting for the pathological ones")
        bad = _pathological_targets(run, targets)
        if not bad or len(bad) >= len(targets):
            raise RuntimeError("centerline extraction gave 0 points and no single target is to blame: "
                               "check the endpoints")
        logger.warning(f"excluding {len(bad)} target(s) (surface point ids {bad}) and retrying")
        f = run([t for t in targets if t not in bad])
    logger.info(f"vtkvmtkPolyDataCenterlines: {time.time() - t0:.1f} s")
    centerline, voronoi = vtk.vtkPolyData(), vtk.vtkPolyData()
    centerline.DeepCopy(f.GetOutput())
    voronoi.DeepCopy(f.GetVoronoiDiagram())
    return centerline, voronoi


def fraction_outside(centerline, surface):
    """Fraction of (an even sample of) the centerline points outside the surface."""
    n = centerline.GetNumberOfPoints()
    if n == 0:
        return 0.0
    # float32, as the vtkPoints VeScan copies the sample into
    sample = vtk_to_numpy(centerline.GetPoints().GetData())[::max(1, n // OUTSIDE_SAMPLE_SIZE)]
    sample = sample.astype(np.float32).astype(float)
    return float(1.0 - points_inside(surface, sample, ENCLOSED_TOLERANCE).mean())


def split(centerline):
    """vtkvmtkCenterlineBranchExtractor (it segfaults on an empty centerline: never called so)."""
    logger.info(f"branch extraction on {centerline.GetNumberOfPoints()} points, {centerline.GetNumberOfCells()} cells")
    t0 = time.time()
    extractor = _cg().vtkvmtkCenterlineBranchExtractor()
    extractor.SetInputData(centerline)
    extractor.SetBlankingArrayName(BLANKING)
    extractor.SetRadiusArrayName(RADIUS)
    extractor.SetGroupIdsArrayName(GROUP_IDS)
    extractor.SetCenterlineIdsArrayName(CENTERLINE_IDS)
    extractor.SetTractIdsArrayName(TRACT_IDS)
    extractor.Update()
    logger.info(f"vtkvmtkCenterlineBranchExtractor: {time.time() - t0:.1f} s")
    return extractor.GetOutput()


def merge(split_centerline, sampling):
    merger = _cg().vtkvmtkMergeCenterlines()
    merger.SetInputData(split_centerline)
    merger.SetRadiusArrayName(RADIUS)
    merger.SetGroupIdsArrayName(GROUP_IDS)
    merger.SetCenterlineIdsArrayName(CENTERLINE_IDS)
    merger.SetTractIdsArrayName(TRACT_IDS)
    merger.SetBlankingArrayName(BLANKING)
    merger.SetResamplingStepLength(sampling)
    merger.SetMergeBlanked(True)
    merger.Update()
    return merger.GetOutput()


def branch_walk(merged):
    """(branches, cell ids): Slicer's CenterlineCurve walk from cell 0. Each visited cell gives
    the points of the first cell of its group; the next cells are the unvisited ones that start
    OR end (then walked reversed) within NEIGHBOUR_TOLERANCE of this cell's end, in index order.
    Positions, not ids: vtkvmtkMergeCenterlines gives cells meeting at one place different ids,
    and does not keep every cell in source-to-target order."""
    n = merged.GetNumberOfCells()
    ids = cell_point_ids(merged)
    xyz = vtk_to_numpy(merged.GetPoints().GetData()).astype(float)
    first, last = xyz[[c[0] for c in ids]], xyz[[c[-1] for c in ids]]
    group = vtk_to_numpy(merged.GetCellData().GetArray(GROUP_IDS))
    first_cell_of_group = {}
    for c, g in enumerate(group.tolist()):
        first_cell_of_group.setdefault(g, c)

    branches, cell_ids, done = [], [], set()

    def walk(c, reverse):
        positions = [merged.GetPoint(int(i)) for i in ids[first_cell_of_group[int(group[c])]]]
        branches.append(positions[::-1] if reverse else positions)
        cell_ids.append(c)
        done.add(c)
        end = first[c] if reverse else last[c]
        near_first = np.sqrt(((first - end) ** 2).sum(1)) <= NEIGHBOUR_TOLERANCE
        near_last = np.sqrt(((last - end) ** 2).sum(1)) <= NEIGHBOUR_TOLERANCE
        for k in np.flatnonzero(near_first | near_last).tolist():
            if k not in done:
                walk(k, reverse=not near_first[k])

    if n:
        walk(0, False)
    return branches, cell_ids


def branch_properties(merged):
    """Rows of 04_branch_properties.csv: Slicer's CenterlineProperties table."""
    to_cells = vtk.vtkPointDataToCellData()
    to_cells.SetInputData(merged)
    to_cells.ProcessAllArraysOff()
    to_cells.AddPointDataArray(RADIUS)
    to_cells.Update()
    radius = to_cells.GetOutput().GetCellData().GetArray(RADIUS)

    geometry = _cg().vtkvmtkCenterlineBranchGeometry()
    geometry.SetInputData(merged)
    geometry.SetRadiusArrayName(RADIUS)
    geometry.SetGroupIdsArrayName(GROUP_IDS)
    geometry.SetBlankingArrayName(BLANKING)
    geometry.SetLengthArrayName("Length")
    geometry.SetCurvatureArrayName("Curvature")
    geometry.SetTorsionArrayName("Torsion")
    geometry.SetTortuosityArrayName("Tortuosity")
    geometry.SetLineSmoothing(False)
    geometry.Update()
    props = geometry.GetOutput().GetPointData()

    rows = []
    for c in range(merged.GetNumberOfCells()):
        ids = merged.GetCell(c).GetPointIds()
        n = ids.GetNumberOfIds()
        start = list(merged.GetPoint(ids.GetId(0))) if n > 0 else [0.0, 0.0, 0.0]
        end = list(merged.GetPoint(ids.GetId(n - 1))) if n > 1 else start
        rows.append({"CellId": c, "AverageRadius": radius.GetValue(c) if radius else None,
                     **{k: props.GetArray(k).GetValue(c) for k in ("Length", "Curvature", "Torsion", "Tortuosity")},
                     "StartPointR": start[0], "StartPointA": start[1], "StartPointS": start[2],
                     "EndPointR": end[0], "EndPointA": end[1], "EndPointS": end[2]})
    return rows


def run(paths, endpoints_lps, cfg):
    """The 04_ files (voronoi; the others with paths.debug) and the raw split (in
    paths.branch_tree, for the tree step); returns the centerline. cfg: config.ExtractionConfig."""
    surface = load_surface(paths.preprocessed)
    centerline, voronoi = extract(surface, endpoints_lps, cfg)
    if cfg.save_voronoi:
        save_surface(voronoi, paths.voronoi)
    if centerline.GetNumberOfPoints() == 0:
        save_surface(centerline, paths.centerline_debug)
        raise RuntimeError(f"the centerline is empty: are the endpoints on the surface? (saved {paths.centerline_debug.name})")
    logger.info(f"centerline: {centerline.GetNumberOfPoints()} points, {centerline.GetNumberOfCells()} cells")

    outside = fraction_outside(centerline, surface)
    if outside > cfg.max_centerline_outside_fraction:
        save_surface(centerline, paths.centerline_debug)
        raise RuntimeError(f"the centerline lies {100 * outside:.1f} % outside the surface (at most "
                           f"{100 * cfg.max_centerline_outside_fraction:.0f} %): inward normals? "
                           f"Saved as {paths.centerline_debug.name}")
    if outside > cfg.warn_centerline_outside_fraction:
        logger.warning(f"the centerline lies {100 * outside:.1f} % outside the surface (healthy: 0.2-4.3 %)")

    split_centerline = split(centerline)
    save_surface(split_centerline, paths.branch_tree)
    if not paths.debug:
        return centerline
    merged = merge(split_centerline, cfg.curve_sampling_distance)
    save_surface(merged, paths.centerline_branches_raw)

    rows = branch_properties(merged)
    with open(paths.branch_properties, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["CellId"])
        writer.writeheader()
        writer.writerows(rows)

    branches, cell_ids = branch_walk(merged)
    with open(paths.branch_curves, "w", encoding="utf-8") as f:
        json.dump(curve_markups(branches, cell_ids), f, indent=2)
    logger.info(f"merged centerline: {merged.GetNumberOfCells()} cells, {len(branches)} branch curves")
    return centerline
