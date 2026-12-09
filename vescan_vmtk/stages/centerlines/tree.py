"""[VeScan stage 5] The branch tree from VMTK's own split: groups, adjacency, roots, generations
and the 05_ files. From vescan/stages/build_graph.py (the approach of SlicerExtension-VMTK's
CenterlineDisassembly), same calls, so the files are identical.

On the split centerline (GroupIds/CenterlineIds/TractIds/Blanking, written by the centerline step
to 05_branch_tree.vtk and read back here):
  - groups: one per GroupId, represented by the longest of its geometrically distinct cells
    (vtkvmtkCenterlineUtilities.GetGroupUniqueCellIds); terminal groups shorter than
    min_branch_length are dropped (real trees have hundreds of sub-millimetre stub tracts),
    short groups inside the tree are kept (see build_groups). Blanked groups (IsGroupBlanked)
    are the bifurcations, the others the branches;
  - adjacency: FindAdjacentCenterlineGroupIds, i.e. TractIds +-1 on the same CenterlineId:
    topology from VMTK's bookkeeping, not from positions;
  - roots: the groups without upstream. The lookup misses the parent of some short tracts
    (111 of 112 orphans on a real tree, mean 0.36 mm): every orphan but the longest is
    re-attached to the group whose last point is within orphan_root_repair_tolerance of its
    first point. Orphans that are dropped groups (terminal spurs) stay roots, with nothing
    below them;
  - generations, topology JSON (virtual root for the veins) and markups: topology.py.
Files: 05_branch_models/ (one model per candidate cell, as CenterlineDisassembly),
05_branch_tree_curves.mrk.json (one curve per branch cell), 05_bifurcation_points.mrk.json,
05_branch_tree_topology.json and 05_branch_tree.vtk = the split without the dropped groups,
plus GroupId, IsBifurcation, Generation, Length and AverageRadius per cell.
"""
from __future__ import annotations

import json
import logging
from collections import Counter

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from vescan_vmtk.surface import add_cell_array, extract_lines, save_surface

from . import topology

logger = logging.getLogger(__name__)

RADIUS, BLANKING, GROUP_IDS, CENTERLINE_IDS, TRACT_IDS = "Radius", "Blanking", "GroupIds", "CenterlineIds", "TractIds"


def _utilities():
    from vmtk import vtkvmtkComputationalGeometryPython
    return vtkvmtkComputationalGeometryPython.vtkvmtkCenterlineUtilities


def read_split(path):
    """The split centerline as VeScan reads it back (plain legacy reader)."""
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    return reader.GetOutput()


def _id_list(fill):
    ids = vtk.vtkIdList()
    fill(ids)
    return [ids.GetId(i) for i in range(ids.GetNumberOfIds())]


def _length(positions):
    return sum(sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5 for a, b in zip(positions[:-1], positions[1:]))


class SplitCenterline:
    """The split centerline with VMTK's group queries."""

    def __init__(self, poly):
        self.poly = poly
        self.cu = _utilities()
        self.radius = poly.GetPointData().GetArray(RADIUS)
        self.group_ids = _id_list(lambda ids: self.cu.GetGroupsIdList(poly, GROUP_IDS, ids))

    def cells_of(self, gid):
        """The geometrically distinct cells of a group."""
        return _id_list(lambda ids: self.cu.GetGroupUniqueCellIds(self.poly, GROUP_IDS, gid, ids))

    def geometry(self, cell):
        ids = self.poly.GetCell(cell).GetPointIds()
        n = ids.GetNumberOfIds()
        positions = [self.poly.GetPoint(ids.GetId(i)) for i in range(n)]
        radii = [self.radius.GetValue(ids.GetId(i)) for i in range(n)] if self.radius is not None else []
        return positions, radii

    def blanked(self, gid):
        return bool(self.cu.IsGroupBlanked(self.poly, GROUP_IDS, BLANKING, gid))

    def adjacency(self):
        out = {}
        for gid in self.group_ids:
            up, down = vtk.vtkIdList(), vtk.vtkIdList()
            self.cu.FindAdjacentCenterlineGroupIds(self.poly, GROUP_IDS, CENTERLINE_IDS, TRACT_IDS, gid, up, down)
            out[gid] = {"upstream": [up.GetId(i) for i in range(up.GetNumberOfIds())],
                        "downstream": [down.GetId(i) for i in range(down.GetNumberOfIds())]}
        return out


def build_groups(split, min_length, adjacency):
    """build_graph's groups: the longest candidate cell of each group, if >= min_length or if a kept
    group lies downstream of it. A short group inside the tree is the only geometry joining its
    children to the rest: dropping it left them as pieces detached by up to min_length in
    05_branch_tree.vtk and, as an orphan root, cut its subtree off the generations."""
    groups = {}
    for gid in split.group_ids:
        cells = split.cells_of(gid)
        sizes = [split.poly.GetCell(c).GetNumberOfPoints() for c in cells]
        if not cells or max(sizes) < 2:
            continue
        best = cells[sizes.index(max(sizes))]
        positions, radii = split.geometry(best)
        length = _length(positions)
        groups[gid] = {"group_id": gid, "cell_id": best, "n_candidate_cells": len(cells),
                       "blanked": split.blanked(gid), "positions": positions, "radii": radii,
                       "length": length, "avg_radius": (sum(radii) / len(radii)) if radii else None,
                       "generation": -1}
    # short groups are dropped only as terminal spurs; repeated, since a dropped spur can leave its
    # short parent one
    short = {gid for gid, g in groups.items() if g["length"] < min_length}
    while True:
        spurs = {gid for gid in short if not any(c in groups for c in adjacency[gid]["downstream"])}
        if not spurs:
            break
        for gid in spurs:
            del groups[gid]
        short -= spurs
    return groups


def repair_orphan_roots(groups, adjacency, roots, tolerance):
    """Every orphan root but the longest is re-attached to the group whose last point is nearest to
    its first point (within tolerance). Returns [main root] + the orphans still unattached."""
    if len(roots) <= 1:
        return roots
    main = max(roots, key=lambda r: groups[r]["length"] if r in groups else -1)
    ends = [(gid, g["positions"][-1]) for gid, g in groups.items()]
    still, repaired = [], 0
    for orphan in roots:
        if orphan == main:
            continue
        if orphan not in groups:
            still.append(orphan)
            continue
        start = groups[orphan]["positions"][0]
        parent, best = None, tolerance
        for gid, end in ends:
            if gid == orphan:
                continue
            d = sum((start[i] - end[i]) ** 2 for i in range(3)) ** 0.5
            if d <= best:
                parent, best = gid, d
        if parent is None:
            still.append(orphan)
            continue
        adjacency[orphan]["upstream"].append(parent)
        adjacency[parent]["downstream"].append(orphan)
        repaired += 1
    if repaired:
        logger.info(f"{repaired} orphan groups re-attached by end-point distance")
    return [main] + still


def instances(split, groups):
    """What is exported: every candidate cell of every kept group."""
    out = []
    for gid in split.group_ids:
        if gid not in groups:
            continue
        cells = split.cells_of(gid)
        for i, cell in enumerate(cells):
            positions, radii = split.geometry(cell)
            if len(positions) < 2:
                continue
            out.append({"group_id": gid, "instance_index": i, "n_instances": len(cells),
                        "blanked": groups[gid]["blanked"], "generation": groups[gid]["generation"],
                        "positions": positions, "radii": radii})
    return out


def save_models(models, out_dir):
    """05_branch_models/: one polyline model per instance (Branch_ / Bifurcation_Model_...)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in models:
        points = vtk.vtkPoints()                 # float32, as VeScan
        line = vtk.vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(len(m["positions"]))
        radius = vtk.vtkDoubleArray()
        radius.SetName(RADIUS)
        for i, p in enumerate(m["positions"]):
            line.GetPointIds().SetId(i, points.InsertNextPoint(p))
            radius.InsertNextValue(m["radii"][i] if m["radii"] else 0.0)
        lines = vtk.vtkCellArray()
        lines.InsertNextCell(line)
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetLines(lines)
        poly.GetPointData().AddArray(radius)
        kind = "Bifurcation_Model" if m["blanked"] else "Branch_Model"
        suffix = "" if m["n_instances"] <= 1 else f"_cell{m['instance_index']}"
        save_surface(poly, out_dir / f"{kind}_group{m['group_id']}_gen{m['generation']}{suffix}.vtk")


def branch_tree(split, groups):
    """05_branch_tree.vtk: the cells of the kept groups (in group order, all candidate cells), with
    the split's arrays plus GroupId, IsBifurcation, Generation, Length, AverageRadius."""
    poly = split.poly
    gid = vtk_to_numpy(poly.GetCellData().GetArray(GROUP_IDS)).astype(int)
    group = [groups.get(int(g)) for g in gid]
    add_cell_array(poly, "GroupId", gid.astype(np.int32))
    add_cell_array(poly, "IsBifurcation", vtk_to_numpy(poly.GetCellData().GetArray(BLANKING)).astype(np.int32))
    add_cell_array(poly, "Generation", np.array([g["generation"] if g else -1 for g in group], np.int32))
    add_cell_array(poly, "Length", np.array([g["length"] if g else 0.0 for g in group]), vtk.VTK_DOUBLE)
    add_cell_array(poly, "AverageRadius", np.array([(g["avg_radius"] or 0.0) if g else 0.0 for g in group]),
                   vtk.VTK_DOUBLE)
    kept = [c for g in split.group_ids if g in groups for c in split.cells_of(g)]
    out = extract_lines(poly, kept)
    out.GetPoints().SetData(numpy_to_vtk(vtk_to_numpy(out.GetPoints().GetData()).astype(np.float32), deep=True))
    return out


def run(paths, cfg, add_virtual_root):
    """The 05_ files from the split in paths.branch_tree (models and markups with paths.debug);
    returns a summary dict. cfg: config.TreeConfig."""
    split = SplitCenterline(read_split(paths.branch_tree))
    adjacency = split.adjacency()
    groups = build_groups(split, cfg.min_branch_length, adjacency)
    roots = [g for g, links in adjacency.items() if not links["upstream"]]
    if not roots:
        raise ValueError("no group without upstream: the tree root cannot be found")
    roots = repair_orphan_roots(groups, adjacency, roots, cfg.orphan_root_repair_tolerance)
    topology.compute_generations(roots, adjacency, groups)

    branches = [g for g in groups.values() if not g["blanked"]]
    unreached = sum(1 for g in groups.values() if g["generation"] < 0)
    children = Counter(len(adjacency[g["group_id"]]["downstream"]) for g in groups.values() if g["blanked"])
    logger.info(f"{len(split.group_ids)} groups in {split.poly.GetNumberOfCells()} split cells; kept {len(groups)} "
                f"({len(branches)} branches, {len(groups) - len(branches)} bifurcations), roots {roots[:5]}"
                f"{'...' if len(roots) > 5 else ''}, max generation "
                f"{max((g['generation'] for g in branches), default=0)}, children per bifurcation {dict(children)}")
    if unreached:
        logger.warning(f"{unreached} groups not reached from the roots")

    models = []
    if paths.debug:
        models = instances(split, groups)
        save_models(models, paths.branch_models_dir)
        curves = [m for m in models if not m["blanked"]]
        with open(paths.branch_tree_curves, "w", encoding="utf-8") as f:
            json.dump(topology.curve_markups([m["positions"] for m in curves],
                                             [f"group{m['group_id']}_gen{m['generation']}" for m in curves]), f, indent=2)
        with open(paths.bifurcation_points, "w", encoding="utf-8") as f:
            json.dump(topology.bifurcation_markups(groups, adjacency), f, indent=2)
    data = topology.build_graph_data(groups, adjacency, roots, add_virtual_root=add_virtual_root,
                                     virtual_root_min_length_fraction=cfg.virtual_root_min_length_fraction)
    with open(paths.branch_tree_topology, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tree = branch_tree(split, groups)
    save_surface(tree, paths.branch_tree)
    return dict(groups=len(groups), branches=len(branches), bifurcations=len(groups) - len(branches),
                roots=data["roots"], models=len(models) if paths.debug else None, branch_tree_cells=tree.GetNumberOfCells(),
                max_generation=max((g["generation"] for g in branches), default=-1))
