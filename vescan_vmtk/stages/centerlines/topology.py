"""The group graph's derived data, in VeScan's build_graph format: generations, topology JSON
(05_branch_tree_topology.json, with the virtual root for the veins), the bifurcation and curve
markups. Ported from vescan/stages/build_graph.py and network.py with byte-identical output
(the same functions vescan_field uses); the walks are vescan_vmtk.group_tree's.

`groups` / `adjacency` / `roots` are build_graph's: groups[g] with positions, blanked, length,
avg_radius, n_candidate_cells, generation; adjacency[g] = {"upstream", "downstream"}.
"""
from __future__ import annotations

import logging

from vescan_vmtk.group_tree import GroupTree
from vescan_vmtk.io import MARKUPS_SCHEMA, control_point, fiducial_markups

logger = logging.getLogger(__name__)

VIRTUAL_ROOT_GROUP_ID = -1           # never a real GroupId (>= 0)


# --------------------------------------------------------------------------- generations and topology
def compute_generations(roots, adjacency, groups):
    """Breadth-first from the roots: generation = blanked groups (bifurcations) crossed; the
    trunk is 0. Writes groups[g]["generation"] and returns {group: generation}."""
    tree = GroupTree.from_groups(groups, adjacency, roots)
    generation = {r: 0 for r in roots}
    for parent, child in tree.bfs_edges():
        generation[child] = generation[parent] + (1 if groups.get(parent, {}).get("blanked") else 0)
    for g, gen in generation.items():
        if g in groups:
            groups[g]["generation"] = gen
    return generation


def find_substantial_roots(roots, tree: GroupTree, min_length_fraction=0.1):
    """The roots heading a real trunk: downstream tree >= min_length_fraction of the longest."""
    lengths = {r: tree.length(tree.subtree(r)) for r in roots}
    longest = max(lengths.values(), default=0.0)
    if longest <= 0.0:
        return list(roots)
    return [r for r in roots if lengths[r] >= longest * min_length_fraction]


def build_graph_data(groups, adjacency, roots, add_virtual_root=False,
                     virtual_root_min_length_fraction=0.1):
    """{"roots", "nodes", "edges"} as VeScan's build_graph_data: one node per group (key =
    GroupId as a string), one edge per parent -> child pair. With add_virtual_root and more
    than one substantial root (veins, confluence), a virtual node (-1, generation -1, not
    blanked) is the parent of the substantial roots; the others stay separate roots."""
    nodes = {str(gid): {"group_id": gid, "blanked": g["blanked"], "generation": g["generation"],
                        "length": g["length"], "avg_radius": g["avg_radius"],
                        "n_candidate_cells": g["n_candidate_cells"]}
             for gid, g in groups.items()}
    edges = [{"parent": gid, "child": child}
             for gid, links in adjacency.items() for child in links["downstream"]]

    if add_virtual_root and len(roots) > 1:
        tree = GroupTree.from_groups(groups, adjacency, roots)
        substantial = find_substantial_roots(roots, tree, virtual_root_min_length_fraction)
        if len(substantial) > 1:
            # where each trunk starts: its first point or that of the first descendant with geometry
            firsts = (tree.first_below(r, lambda g: g in groups) for r in substantial)
            starts = [groups[g]["positions"][0] for g in firsts if g is not None]
            centroid = ([sum(p[i] for p in starts) / len(starts) for i in range(3)]
                        if starts else [0.0, 0.0, 0.0])
            nodes[str(VIRTUAL_ROOT_GROUP_ID)] = {
                "group_id": VIRTUAL_ROOT_GROUP_ID, "virtual": True, "blanked": False,
                "generation": -1, "length": 0.0, "avg_radius": None, "n_candidate_cells": 0,
                "position": centroid}
            edges = edges + [{"parent": VIRTUAL_ROOT_GROUP_ID, "child": r} for r in substantial]
            stubs = [r for r in roots if r not in set(substantial)]
            roots = [VIRTUAL_ROOT_GROUP_ID] + stubs
            logger.info(f"virtual root above {len(substantial)} roots; {len(stubs)} roots stay separate")
    return {"roots": roots, "nodes": nodes, "edges": edges}


# --------------------------------------------------------------------------- Slicer markups
def bifurcation_markups(groups, adjacency, coordinate_space="LPS"):
    """One point per blanked group, at its first point, labelled with the number of children."""
    bif = [g for g in groups.values() if g["blanked"]]
    labels = [f"bifurcation_group{g['group_id']}_{len(adjacency[g['group_id']]['downstream'])}children"
              for g in bif]
    return fiducial_markups("bifurcations", labels, [g["positions"][0] for g in bif], coordinate_space)


def curve_markups(branches, names, coordinate_space="LPS", base_name="branch"):
    """One open curve per branch (list of positions), named "<base_name> (<name>)"."""
    markups = [{"type": "Curve", "coordinateSystem": coordinate_space, "coordinateUnits": "mm",
                "locked": False, "labelFormat": "%N-%d", "name": f"{base_name} ({name})",
                "controlPoints": [control_point(i + 1, "", p) for i, p in enumerate(positions)]}
               for name, positions in zip(names, branches)]
    return {"@schema": MARKUPS_SCHEMA, "markups": markups}
