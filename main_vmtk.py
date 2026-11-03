#!/usr/bin/env python3
"""VeScan VMTK pipeline (the VMTK centerlines on vescan_vmtk's stages): one patient or a batch,
everything set in the config.

    python3 main_vmtk.py --config configs/vmtk/example.json [--structures artery veins]

Run it from the conda env with vtk + vtkvmtk (BUILD_GUIDE.md). See README.md and
vescan_vmtk/main.py.
"""
from vescan_vmtk.main import main

if __name__ == "__main__":
    main()
