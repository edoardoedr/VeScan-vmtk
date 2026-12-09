# Stage `centerlines` (VMTK)

[← README](../README.md) · [surfaces](surfaces.md) · [centerlines](centerlines.md) · [anatomy](anatomy.md) · [surface_labels](surface_labels.md) · [clip](clip.md)

The centerline tree with VMTK: endpoints, network, centerline and branch graph. Module [`vescan_vmtk/stages/centerlines/`](../vescan_vmtk/stages/centerlines/). They follow 3D Slicer's Extract Centerline (SlicerExtension-VMTK) and use VMTK's filters directly (`vtk` + `vtkvmtk`), in the same order and with the same parameters.

| Input | Output |
|---|---|
| `final_export_<s>/supporting_files/01_preprocessed.vtk` ([surfaces](surfaces.md)) | `supporting_files/04_voronoi.vtk`, `05_branch_tree.vtk`, `05_branch_tree_topology.json`, read by every later stage |

## endpoints: the automatic endpoints

- **Coordinate space**: the work happens in RAS, the space of Slicer's scene, because the bounding-box seeds depend on it. The surface is reduced to its largest component.
- **Approximate network** (`vtkvmtkPolyDataNetworkExtraction`), seeded at a bounding-box corner. The 8 corners are tried until the network spans at least `min_healthy_network_bbox_coverage` (90 %) of the surface's diagonal: an unlucky seed can stop the traversal almost at once.
- **Start point**: the widest point of the whole network, with the radius measured as the distance to the surface. The network's own radius can be badly off; on one patient it was 70 % too large. For the veins this is an interior confluence point, not a leaf. `start_point` (LPS) overrides it: the nearest leaf to it becomes the start point.
- **Network again**: it is extracted a second time from the start point.
- **Targets**: the network leaves, minus those farther from the surface than `endpoint_distance_radius_factor` × the radius of their branch. A bad endpoint makes the centerline filter return nothing.

## network (only with `pipeline.debug_files`)

The approximate network from the start point, with geometry arrays (length, curvature, torsion, tortuosity, Frenet frame). It is for inspection only: no later step reads it, and without debug files it is skipped.

## centerline: `vtkvmtkPolyDataCenterlines`

1. **Tessellation**: the surface is capped (`vtkvmtkCapPolyData`), and the Delaunay tessellation is built as the filter would build it. The tetrahedra whose circumcentre lies **outside** the surface are then removed: each would put a Voronoi vertex outside the vessel for the tracer to wander into. On the surface that motivated it, this brought the Voronoi diagram's maximum radius from 365 mm to 18.5 mm.
2. **Normals**: if the filter would orient the normals inward, `FlipNormals` is set. Otherwise inside and outside swap and the centerline leaves the patient.
3. **Centerlines**: from the start point to every target, with cost 1/R. If a pathological target makes the run return no points, the targets are bisected to find it, and the run is repeated without it.
4. **Outside check**: a centerline more than `max_centerline_outside_fraction` (25 %) outside the surface is rejected and saved as `04_centerline_FAILED_debug.vtk` (healthy runs: 0.2-4.3 %).
5. **Branch split**: `vtkvmtkCenterlineBranchExtractor`, the slow step (minutes on a dense tree). It does not change the geometry: it cuts the ~500 overlapping source-to-target paths into tracts and labels them `GroupIds` / `CenterlineIds` / `TractIds` / `Blanking`.

`04_voronoi.vtk` (the Voronoi diagram, with `save_voronoi`) is always written. With debug files there are also `04_centerline_branches_raw.vtk` (the split merged by `vtkvmtkMergeCenterlines`), `04_branch_properties.csv` (length, radius, curvature, torsion, tortuosity per branch) and `04_branch_curves.mrk.json` (one Slicer curve per branch).

## tree: groups, roots, generations

- **Groups**: one per `GroupIds` value, measured on the longest of its distinct cells (`vtkvmtkCenterlineUtilities`). The blanked groups are the bifurcations, the others the branches. Terminal groups shorter than `min_branch_length` (1 mm) are dropped, iteratively: real trees have hundreds of sub-millimetre stub tracts. A short group inside the tree is kept, since it is the only geometry joining its children to the rest.
- **Adjacency**: from VMTK's own bookkeeping (`FindAdjacentCenterlineGroupIds`: `TractIds` ± 1 on the same `CenterlineIds`), not from positions.
- **Roots**: the groups without upstream. The lookup misses the parent of some short tracts, so every orphan but the longest is re-attached to the group whose last point is within `orphan_root_repair_tolerance` (0.5 mm) of its first point.
- **Generations**: parent branch g, bifurcation g, children g + 1. For the veins a virtual root joins the main trunks (`add_virtual_root_for_veins`).
- `05_branch_tree.vtk`: the split without the dropped groups. It keeps VMTK's `GroupIds`/`CenterlineIds`/`TractIds`/`Blanking` and adds `GroupId`, `IsBifurcation`, `Generation`, `Length`, `AverageRadius`.
- `05_branch_tree_topology.json`: roots, nodes and edges.
- With debug files, also in `supporting_files/debug/`: `02_endpoints.mrk.json`, `03_network.vtk`, `03_network_curve.mrk.json`, `05_branch_models/` (one model per group cell), `05_bifurcation_points.mrk.json`, `05_branch_tree_curves.mrk.json`.

## Time

On an M2 CPU the centerlines take 2-8 min per structure: artery ~490 s, veins ~470 s, airways ~120 s. Most of it, 80-85 %, is `vtkvmtkCenterlineBranchExtractor`. Every other stage together takes about 25 s per structure.

## Configuration (`pipeline.centerlines`)

| Key | Default | Meaning |
|---|---|---|
| `endpoints.start_point` | null | LPS `[x, y, z]`; null = the widest point of the tree |
| `endpoints.endpoint_distance_radius_factor` | 1.5 | drop leaves farther from the surface than this × their branch radius |
| `endpoints.min_healthy_network_bbox_coverage` | 0.9 | try the next seed corner below this coverage |
| `endpoints.network_advancement_ratio` | 1.05 | |
| `network.advancement_ratio` | 1.05 | |
| `network.compute_geometry` | true | geometry arrays on `03_network.vtk` |
| `extraction.curve_sampling_distance` | 1.0 mm | merged centerline and curves |
| `extraction.simplify_voronoi` | false | as modern Slicer |
| `extraction.resample_before_split` | 1.0 mm | resample the centerline before the branch split (null = no) |
| `extraction.delaunay_tolerance` | 0.001 | fraction of the bounding-box diagonal |
| `extraction.max_centerline_outside_fraction` | 0.25 | reject the centerline above this |
| `extraction.warn_centerline_outside_fraction` | 0.10 | warn above this |
| `extraction.save_voronoi` | true | write `04_voronoi.vtk` |
| `tree.min_branch_length` | 1.0 mm | shorter terminal groups are dropped (short groups inside the tree are kept) |
| `tree.orphan_root_repair_tolerance` | 0.5 mm | |
| `tree.add_virtual_root_for_veins` | true | |
| `tree.virtual_root_min_length_fraction` | 0.1 | a vein root goes under the virtual root when its downstream tree is at least this fraction of the longest one |
