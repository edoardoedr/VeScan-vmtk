"""[VeScan stage 3] The approximate network of the surface: 03_network.vtk and one curve per
branch in 03_network_curve.mrk.json. From vescan/stages/network.py (Slicer's
ExtractCenterlineLogic.extractNetwork), same filters, so the files are identical.

vtkvmtkPolyDataNetworkExtraction runs on 01_preprocessed (LPS) opened at the start point, then
(compute_geometry) vtkvmtkCenterlineGeometry adds Length, Curvature, Torsion, Tortuosity and the
Frenet frame; their NaN (straight segments) are set to 0, because legacy readers refuse a
"nan" token. A CellId array lets Slicer colour each branch (Scalars > CellId, Random).
Nothing downstream reads the network: it is for inspection.
"""
from __future__ import annotations

import json
import logging

import numpy as np
from vtk.util.numpy_support import vtk_to_numpy

from vescan_vmtk.surface import add_cell_id_array, load_surface, save_surface

from .endpoints import extract_network
from .topology import curve_markups

logger = logging.getLogger(__name__)


def zero_nan(poly):
    """Replace NaN/Inf in every float point/cell array, in place; returns how many."""
    import vtk
    total = 0
    for data in (poly.GetPointData(), poly.GetCellData()):
        for i in range(data.GetNumberOfArrays()):
            arr = data.GetArray(i)
            if arr is None or arr.GetDataType() not in (vtk.VTK_FLOAT, vtk.VTK_DOUBLE):
                continue
            values = vtk_to_numpy(arr)              # a view: writes go into the array
            bad = ~np.isfinite(values)
            if bad.any():
                logger.warning(f"array {arr.GetName()}: {int(bad.sum())} non-finite values set to 0")
                values[bad] = 0.0
                total += int(bad.sum())
    return total


def extract(surface, start_position, compute_geometry=True, advancement_ratio=1.05):
    from vmtk import vtkvmtkComputationalGeometryPython as cg
    network = extract_network(surface, start_position, advancement_ratio)
    if compute_geometry:
        geometry = cg.vtkvmtkCenterlineGeometry()
        geometry.SetInputData(network)
        geometry.SetLengthArrayName("Length")
        geometry.SetCurvatureArrayName("Curvature")
        geometry.SetTorsionArrayName("Torsion")
        geometry.SetTortuosityArrayName("Tortuosity")
        geometry.SetFrenetTangentArrayName("FrenetTangent")
        geometry.SetFrenetNormalArrayName("FrenetNormal")
        geometry.SetFrenetBinormalArrayName("FrenetBinormal")
        geometry.Update()
        network = geometry.GetOutput()
        zero_nan(network)
    add_cell_id_array(network)
    return network


def run(paths, endpoints_lps, cfg):
    """03_network.vtk and 03_network_curve.mrk.json; cfg: config.NetworkConfig."""
    surface = load_surface(paths.preprocessed)
    network = extract(surface, endpoints_lps[0], cfg.compute_geometry, cfg.advancement_ratio)
    save_surface(network, paths.network)
    branches = [[list(network.GetPoint(network.GetCell(c).GetPointId(i)))
                 for i in range(network.GetCell(c).GetNumberOfPoints())]
                for c in range(network.GetNumberOfCells())]
    with open(paths.network_curve, "w", encoding="utf-8") as f:
        json.dump(curve_markups(branches, range(len(branches))), f, indent=2)
    logger.info(f"network: {network.GetNumberOfPoints()} points, {network.GetNumberOfCells()} branches")
    return network
