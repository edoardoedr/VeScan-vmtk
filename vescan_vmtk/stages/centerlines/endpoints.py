"""[VeScan stage 2] Automatic endpoints of a vessel surface: the start point (trunk/confluence)
plus one target per network leaf. From vescan/stages/endpoints.py (the "Auto-detect endpoints" of
Slicer's ExtractCenterline), same filters and order, so 02_endpoints.mrk.json is identical.

Steps, on 01_preprocessed.vtk flipped to RAS (Slicer's scene space: the bounds-corner seeds and
so the network depend on it) and reduced to its largest component:
  1. network (vtkvmtkPolyDataNetworkExtraction) from a hole punched at a bounding-box corner,
     trying the 8 corners until the network spans >= min_healthy_coverage of the surface's
     bounding-box diagonal: an unlucky seed can stop the traversal almost at once (on R01-091
     the first corner gave 31 cells, coverage 0.26, the others ~1530 cells);
  2. start point = the widest point of the whole network (leaves and interior points), its
     radius MEASURED as the distance to the surface: the network's own Radius was 70 % too
     large on one patient's right pulmonary artery and moved the root there. Veins converge on
     an interior confluence point, which a leaf-only search could never find;
  3. the network is extracted again with the hole at that start point (so it matches the one the
     network stage builds) and the start point is snapped onto it;
  4. targets = the network leaves; a leaf farther from the surface than
     endpoint_distance_radius_factor x the largest radius of its branch is dropped (a bad
     endpoint makes vtkvmtkPolyDataCenterlines return nothing and the branch extractor crash).
With a configured start point, the nearest leaf to it is the start point (Slicer's rule).
The markups are written in LPS, start point first and unselected (Slicer's convention).
"""
from __future__ import annotations

import json
import logging

import vtk

from vescan_vmtk.io import MARKUPS_SCHEMA
from vescan_vmtk.surface import flip_lps_ras, keep_largest_connected_component, load_surface

logger = logging.getLogger(__name__)

RADIUS, TOPOLOGY, MARKS = "Radius", "Topology", "Marks"


def _vmtk_misc():
    from vmtk import vtkvmtkMiscPython
    return vtkvmtkMiscPython


def open_surface_at_point(poly, position):
    """Delete one cell at the surface point nearest to `position` (in place): the hole the
    network traversal starts from. As ExtractCenterlineLogic.openSurfaceAtPoint()."""
    locator = vtk.vtkPointLocator()
    locator.SetDataSet(poly)
    locator.BuildLocator()
    point_id = locator.FindClosestPoint(position)
    if point_id < 0:
        raise ValueError("cannot open an empty surface")
    poly.BuildLinks()
    cells = vtk.vtkIdList()
    poly.GetPointCells(point_id, cells)
    if cells.GetNumberOfIds() > 0:
        poly.DeleteCell(cells.GetId(0))
        poly.RemoveDeletedCells()


def extract_network(surface, hole_position=None, advancement_ratio=1.05):
    """vtkvmtkPolyDataNetworkExtraction on the cleaned, triangulated surface opened at
    hole_position (default: the nearest point to the lowest bounding-box corner)."""
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputData(surface)
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(cleaner.GetOutputPort())
    triangles.Update()
    opened = triangles.GetOutput()
    if hole_position is None:
        b = opened.GetBounds()
        hole_position = [b[0], b[2], b[4]]
    open_surface_at_point(opened, hole_position)

    extraction = _vmtk_misc().vtkvmtkPolyDataNetworkExtraction()
    extraction.SetInputData(opened)
    extraction.SetAdvancementRatio(advancement_ratio)
    extraction.SetRadiusArrayName(RADIUS)
    extraction.SetTopologyArrayName(TOPOLOGY)
    extraction.SetMarksArrayName(MARKS)
    extraction.Update()
    return extraction.GetOutput()


def _diagonal(poly):
    if poly is None or poly.GetNumberOfPoints() == 0:
        return 0.0
    b = poly.GetBounds()
    return vtk.vtkMath.Norm([b[1] - b[0], b[3] - b[2], b[5] - b[4]])


def extract_network_robust(surface, min_healthy_coverage=0.9, advancement_ratio=1.05):
    """The network from the first bounding-box corner whose result spans >= min_healthy_coverage
    of the surface's diagonal, otherwise the best one (coverage, then cell count)."""
    b = surface.GetBounds()
    corners = [[x, y, z] for x in (b[0], b[1]) for y in (b[2], b[3]) for z in (b[4], b[5])]
    diagonal = _diagonal(surface)
    best, best_score = None, (-1.0, -1)
    for i, corner in enumerate(corners):
        network = extract_network(surface, corner, advancement_ratio)
        coverage = _diagonal(network) / diagonal if diagonal > 0 else 0.0
        logger.info(f"network seed {i + 1}/{len(corners)} at {[round(c, 1) for c in corner]}: "
                    f"{network.GetNumberOfCells()} cells, coverage {coverage:.3f}")
        score = (coverage, network.GetNumberOfCells())
        if score > best_score:
            best, best_score = network, score
        if coverage >= min_healthy_coverage:
            break
    if best_score[0] < min_healthy_coverage:
        logger.warning(f"no network seed reached coverage {min_healthy_coverage} (best {best_score[0]:.3f}): "
                       f"the start point is worth checking")
    return best


def end_points(network, start_position=None, surface=None):
    """[start point, targets...]: start = the leaf nearest to start_position if given, otherwise
    the widest point of the network (radius measured as the distance to `surface`)."""
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputData(network)
    cleaner.Update()
    net = cleaner.GetOutput()
    net.BuildCells()
    net.BuildLinks(0)
    pts = net.GetPoints()

    leaves = vtk.vtkIdList()                    # insertion order matters: it is the target order
    start_id, best_d2 = -1, 0.0
    cells = vtk.vtkIdList()
    for c in range(net.GetNumberOfCells()):
        cell = net.GetCell(c)
        n = cell.GetNumberOfPoints()
        if n < 2:
            continue
        for k in (0, n - 1):
            pid = cell.GetPointId(k)
            net.GetPointCells(pid, cells)
            if cells.GetNumberOfIds() != 1:
                continue
            leaves.InsertUniqueId(pid)
            if start_position is not None:
                d2 = vtk.vtkMath.Distance2BetweenPoints(pts.GetPoint(pid), start_position)
                if start_id < 0 or d2 < best_d2:
                    start_id, best_d2 = pid, d2
    if leaves.GetNumberOfIds() == 0:
        return []

    if start_position is None:
        radius_array = net.GetPointData().GetArray(RADIUS)
        distance = vtk.vtkImplicitPolyDataDistance()
        distance.SetInput(surface)
        radius = [abs(distance.EvaluateFunction(pts.GetPoint(i))) for i in range(pts.GetNumberOfPoints())]
        start_id = max(range(pts.GetNumberOfPoints()), key=lambda i: radius[i])
        by_array = f"{radius_array.GetValue(start_id):.2f} mm" if radius_array else "n/a"
        logger.info(f"start point = widest point of the tree {[round(c, 2) for c in pts.GetPoint(start_id)]}: "
                    f"{radius[start_id]:.2f} mm to the surface, {by_array} by the network's Radius"
                    f"{'' if leaves.IsId(start_id) >= 0 else ' (an interior confluence point)'}")
    return [list(pts.GetPoint(start_id))] + [list(pts.GetPoint(leaves.GetId(i)))
                                             for i in range(leaves.GetNumberOfIds())
                                             if leaves.GetId(i) != start_id]


def branch_radii(network, positions):
    """For each position, the largest Radius along the network cell(s) of its nearest network
    point: the tip value collapses towards 0, the branch's maximum is its real calibre."""
    radius = network.GetPointData().GetArray(RADIUS)
    if radius is None:
        logger.warning("the network has no Radius array: every endpoint will be dropped")
        return [0.0] * len(positions)
    network.BuildLinks(0)
    locator = vtk.vtkPointLocator()
    locator.SetDataSet(network)
    locator.BuildLocator()
    out, cells = [], vtk.vtkIdList()
    for position in positions:
        pid = locator.FindClosestPoint(position)
        network.GetPointCells(pid, cells)
        r = float(radius.GetValue(pid))
        for i in range(cells.GetNumberOfIds()):
            cell = network.GetCell(cells.GetId(i))
            for j in range(cell.GetNumberOfPoints()):
                r = max(r, float(radius.GetValue(cell.GetPointId(j))))
        out.append(r)
    return out


def near_surface(surface, positions, radii, factor):
    """The positions within factor x radius of the nearest surface point; the others are logged."""
    locator = vtk.vtkPointLocator()
    locator.SetDataSet(surface)
    locator.BuildLocator()
    kept = []
    for position, r in zip(positions, radii):
        nearest = surface.GetPoint(locator.FindClosestPoint(position))
        d = vtk.vtkMath.Distance2BetweenPoints(position, nearest) ** 0.5
        if d > factor * r:
            logger.warning(f"endpoint {list(position)} dropped: {d:.2f} mm from the surface, more than "
                           f"{factor} x local radius {r:.2f} mm")
            continue
        kept.append(position)
    return kept


def endpoints_markups(positions_lps):
    """The Slicer fiducial markups VeScan writes (its own display block, start point unselected)."""
    points = [{"id": str(i + 1), "label": f"F-{i + 1}", "description": "", "associatedNodeID": "",
               "position": [float(p[0]), float(p[1]), float(p[2])],
               "orientation": [-1.0, -0.0, -0.0, -0.0, -1.0, -0.0, 0.0, 0.0, 1.0],
               "selected": i != 0, "locked": False, "visibility": True, "positionStatus": "defined"}
              for i, p in enumerate(positions_lps)]
    display = {"visibility": True, "opacity": 1.0, "color": [0.4, 1.0, 0.0],
               "selectedColor": [1.0, 0.5000076295109483, 0.5000076295109483], "activeColor": [0.4, 1.0, 0.0],
               "propertiesLabelVisibility": False, "pointLabelsVisibility": True, "textScale": 3.0,
               "glyphType": "Sphere3D", "glyphScale": 3.0, "glyphSize": 5.0, "useGlyphScale": True,
               "sliceProjection": False, "sliceProjectionUseFiducialColor": True,
               "sliceProjectionOutlinedBehindSlicePlane": False, "sliceProjectionColor": [1.0, 1.0, 1.0],
               "sliceProjectionOpacity": 0.6, "lineThickness": 0.2, "lineColorFadingStart": 1.0,
               "lineColorFadingEnd": 10.0, "lineColorFadingSaturation": 1.0, "lineColorFadingHueOffset": 0.0,
               "handlesInteractive": False, "snapMode": "toVisibleSurface"}
    return {"@schema": MARKUPS_SCHEMA,
            "markups": [{"type": "Fiducial", "coordinateSystem": "LPS", "coordinateUnits": "mm", "locked": False,
                         "fixedNumberOfControlPoints": False, "labelFormat": "%N-%d",
                         "lastUsedControlPointNumber": len(points), "controlPoints": points,
                         "measurements": [], "display": display}]}


def _flip(p):
    return [-p[0], -p[1], p[2]]


def detect(surface_path, cfg):
    """Endpoints of the surface (LPS list, start point first). cfg: config.EndpointsConfig."""
    surface = keep_largest_connected_component(flip_lps_ras(load_surface(surface_path)))
    start = _flip(cfg.start_point) if cfg.start_point is not None else None

    network = extract_network_robust(surface, cfg.min_healthy_network_bbox_coverage,
                                     cfg.network_advancement_ratio)
    positions = end_points(network, start, surface)
    if not positions:
        raise RuntimeError("no endpoints detected: is the surface a single tubular network?")
    if start is None:
        refined = extract_network(surface, positions[0], cfg.network_advancement_ratio)
        locator = vtk.vtkPointLocator()
        locator.SetDataSet(refined)
        locator.BuildLocator()
        positions[0] = list(refined.GetPoints().GetPoint(locator.FindClosestPoint(positions[0])))

    # the start point is exempt: losing it is fatal, and it sits at 0.4-0.9 x its own radius
    radii = branch_radii(network, positions)
    positions = positions[:1] + near_surface(surface, positions[1:], radii[1:],
                                             cfg.endpoint_distance_radius_factor)
    if len(positions) < 2:
        raise RuntimeError("fewer than 2 endpoints left after the distance filter: check the surface")
    return [_flip(p) for p in positions]


def write(path, positions_lps):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(endpoints_markups(positions_lps), f, indent=4)
