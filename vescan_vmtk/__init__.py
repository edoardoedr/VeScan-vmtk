"""vescan_vmtk: VeScan's pipeline with the VMTK centerlines, on the same stages as vescan_field.

The package is a copy of vescan_field; only the centerlines stage differs (VMTK endpoints,
network, centerline and branch tree instead of the field method). Inputs are the masks
(<name>.nii.gz) of the patient folder; no store is needed.

Generic part:
    config        typed JSON config (batch + pipeline, one section per stage)
    log           logging: console + one file per patient
    volume        mask reading and CT grid geometry
    io            JSON, Slicer markups
    paths         every output path (VeScan's names and layout)
    surface       VTK surface utilities shared by the stages
    group_tree    the group graph of the topology JSON
    centerline_distance  nearest centerline segment per point (vtkvmtkPolyBallLine's metric)
    lobes         lobe order, mask names, sides
    orchestrator  patient -> structures -> masks -> enabled stages

Stages (vescan_vmtk/stages/<name>/, see vescan_vmtk/stages/__init__.py).
"""
