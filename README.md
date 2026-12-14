<p align="center"><img src="docs/images/logo/vescan_logo_512.png" alt="VeScan logo" width="160"></p>

# VeScan-vmtk

**VeScan** — a toolkit for vessel tree cutting, anatomical branch assignment, and crossing-vessel characterization.

Given a set of vessel segmentations (arteries, veins, pulmonary airways) as input, VeScan turns the raw vessel tree into a fully labeled anatomical graph. Starting from the segmentation masks, it:

- builds a **hierarchical centerline tree** (trunk → bifurcations → branches) using VMTK's centerline extraction;
- assigns every branch/bifurcation to its corresponding **anatomical segment** (lobar bronchus/artery/vein, main trunk, ...);
- detects **crossing vessels** (branches that cross into a neighbouring pulmonary lobe), together with the **interlobar fissures** they cross;
- **cuts the vessel tree** to a chosen number of generations.

Everything is driven by a single JSON config file, for one patient or an entire dataset processed in parallel, using the `vtk` + `vtkvmtk` libraries directly.

VeScan-vmtk has a VMTK-free twin, [VeScan-field](https://github.com/edoardoedr/VeScan-field), which builds the centerlines from the segmentation network's continuous field instead. The two run the same stages and write the same files.

## Table of contents

- [Overview](#overview)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Experiment configuration (JSON)](#experiment-configuration-json)
- [Visualizing results in 3D Slicer](#visualizing-results-in-3d-slicer)
- [Repository layout](#repository-layout)
- [The pipeline in detail](#the-pipeline-in-detail)
- [main_vmtk.py and the vescan_vmtk package](#main_vmtkpy-and-the-vescan_vmtk-package)
- [Important conventions](#important-conventions)

## Overview

VeScan works on one folder per patient holding the binary masks `<name>.nii.gz`:
- the five lobes;
- `lung_arteries`, `lung_veins`, `lung_airways`, `lung_airways_wall` (TotalSegmentator's names).

They can come from [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (`total` and `lung_vessels` tasks), or from `batch_segment.py` of the [haversack fork](https://github.com/edoardoedr/haversack), which runs the same models over a whole dataset.

From these, VeScan builds a **hierarchical centerline tree** (trunk → bifurcations → branches), including:

- conversion of the masks into closed surfaces, with the lobes merged into one labelled mesh and the **interlobar fissures** extracted from it;
- preprocessing of the vessel surface (largest component, decimation to a chosen number of points);
- automatic detection of the vessel's endpoints;
- extraction of the accurate VMTK centerline (`vtkvmtkPolyDataCenterlines`), and optionally of a fast approximate network;
- construction of the authoritative bifurcation graph, from VMTK's topology rather than from spatial heuristics;
- assigning each branch/bifurcation to the pulmonary lobe(s) it reaches ("lobe reachability");
- classifying each branch/bifurcation into a precise anatomical segment (trachea/bronchi, pulmonary trunk/arteries, venous trunks/veins);
- detecting **crossing vessels**, the branches that cross an interlobar fissure into a neighbouring lobe, and classifying each one as interlobar or translobar, with lengths and angles;
- labelling the vessel surface with all of the above, for visualization;
- as the last step, cutting the tree to a chosen number of generations and clipping the labelled surface at the cut.

Each stage is a plain Python package under `vescan_vmtk/stages/`, run in-process by `vescan_vmtk/orchestrator.py`, which `vescan_vmtk/main.py` calls once per patient: for a single patient, or for a whole dataset processed in parallel. A single JSON config file drives everything: which stages run, every tuning parameter, and whether to process one patient or many.

This package replaces the `vescan/` package of the first release of this repository. Its outputs are the same, in the layout described below.

## Installation

The pipeline needs **VTK + a VMTK build with a working Python wrapping** (`from vmtk import vtkvmtkComputationalGeometryPython`). PyPI wheels of `vtk`/`itk` are runtime-only and cannot compile vtkVmtk, so VMTK is built from source in a conda environment, against conda-forge's VTK and ITK. **[BUILD_GUIDE.md](BUILD_GUIDE.md)** has the full steps, verified end to end on macOS arm64 (the same build also runs on Linux); in short:

Python 3.12 and VTK 9.6.2, the versions of 3D Slicer 5.12:

```bash
conda create -n vescan python=3.12 -y
conda activate vescan
conda install -c conda-forge --override-channels "vtk=9.6.2" "itk=5.4" "libitk-devel=5.4" cmake compilers \
  "numpy=2.4" "scipy=1.17" pip -y

git clone https://github.com/edoardoedr/vmtk.git        # fork of vmtk/vmtk; verified at commit 7efa98c
cmake -S vmtk -B vmtk-build-dir -DVMTK_USE_SUPERBUILD=OFF \
  -DVTK_DIR=$CONDA_PREFIX/lib/cmake/vtk-9.6 -DITK_DIR=$CONDA_PREFIX/lib/cmake/ITK-5.4 \
  -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python3.12 \
  -DPython3_ROOT_DIR=$CONDA_PREFIX -DPython3_FIND_STRATEGY=LOCATION \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
LIBRARY_PATH=$CONDA_PREFIX/lib cmake --build vmtk-build-dir -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)
cmake --install vmtk-build-dir --prefix "$CONDA_PREFIX"

# then VeScan itself, in the same environment
git clone https://github.com/edoardoedr/VeScan-vmtk
cd VeScan-vmtk
pip install "SimpleITK==2.5.5" -e ".[test]"   # numpy, scipy, SimpleITK, pyfqmr; vtk and vmtk stay conda's
python -m pytest tests/vmtk
```

`vtk` and `vmtk` are deliberately not pip dependencies: a pip `vtk` would replace the conda one VMTK was compiled against. Install the other packages with `pip`, not `conda install`, for the same reason. SimpleITK comes from pip too: conda-forge's build clashes with the ITK libraries that the VMTK build needs. Keep VTK 9.6: the anatomy stage gives different results on VTK 9.7. BUILD_GUIDE also documents the issues hit along the way: non-obvious CMake flags, linker flags on macOS, a wrong default install path.

## Quick start

1. **Segment** the CT scans: one folder per patient with the masks listed in the [Overview](#overview).
2. **Configure**: copy [`configs/vmtk/example.json`](configs/vmtk/example.json), which has every key with its standard value, and set the three folders:

   ```json
   "batch": {
     "enabled": true,
     "patients_root_dir": "/data/my_dataset/segmentations",
     "surfaces_root_dir": "/data/my_dataset/surfaces",
     "results_root_dir": "/data/my_dataset/results",
     ...
   ```

3. **Run** from the repo root, in the VMTK environment (or with the `vescan-vmtk` command after `pip install`):

   ```bash
   python main_vmtk.py --config my_dataset.json                     # every patient, one after the other
   python main_vmtk.py --config my_dataset.json --jobs 4            # 4 patients at a time
   python main_vmtk.py --config my_dataset.json --structures artery # one structure only
   ```

4. **Look** at `results/<patient>/final_export_<structure>/` in 3D Slicer (see [below](#visualizing-results-in-3d-slicer)), and collect the crossing statistics of the whole dataset with `python statistics_scripts/aggregate_statistics.py results/ -o crossings.xlsx`.

A structure takes 2-8 min, mostly in VMTK's branch extraction. Patients are independent, so `--jobs` scales a dataset almost linearly while memory lasts (a few GB per process).

## Experiment configuration (JSON)

The only input of `main_vmtk.py` is a JSON config ([`configs/vmtk/example.json`](configs/vmtk/example.json) lists every key). On the command line there are only:
- `--structures`: a subset of the enabled structures;
- `--jobs N`: N patients at a time, one process each, default 1.

**Rules.**
- Every key has a default, and `null` means "the default", so an experiment file only needs what it changes.
- The example's values are the code defaults: the standard parameters of our runs.
- An **unknown key is an error**, as is a wrong type: a typo is caught, not silently ignored.
- Relative paths are relative to the config file.

| Section | What it sets |
|---|---|
| `batch.enabled` | `false`: the three folders below belong to **one** patient. `true`: every subfolder of `patients_root_dir` that holds the masks of the first enabled structure is a patient, with its own subfolder in the other two |
| `batch.patients_root_dir` | the segmentations: masks `<name>.nii.gz` |
| `batch.surfaces_root_dir` | the patient-level surfaces: lobes, lobe mesh, fissures, raw vessel surfaces |
| `batch.results_root_dir` | the per-structure outputs (`final_export_<structure>/`) and `pipeline.log` |
| `batch.structures.<artery\|veins\|airways>` | `enabled`, and `classes`: the masks whose union is the structure (airways = `lung_airways` + `lung_airways_wall`) |
| `pipeline.stages.<name>` | one switch per stage |
| `pipeline.debug_files` | `true`: also write the files no stage reads (endpoints, approximate network, branch models, Slicer markups, legends), in `supporting_files/debug/` |
| `pipeline.lobes` | `enabled`: the active lobes (`RUL RML RLL LLL LUL`); `names`: mask names, if not TotalSegmentator's |
| `pipeline.<stage>` | that stage's parameters, described in [its page](#the-pipeline-in-detail); `pipeline.centerlines` has one sub-section per step (`endpoints`, `network`, `extraction`, `tree`) |
| `logging` | `level` (DEBUG/INFO/WARNING/ERROR) and `file_name` (`pipeline.log` in each patient's results folder; `null` = console only) |

**Parameters you are likely to change.**
- `pipeline.clip.max_generations` (8): how many generations the cut keeps.
- `pipeline.clip.generation_lobes` (`null` = all): the lobes where `max_generations` applies, e.g. `["RUL", "RML"]`; the other lobes are not cut (needs the anatomy stage).
- `pipeline.surfaces.preprocess.target_points` (100000): the size of the surface VMTK works on; about 100k points gives a good tree.
- `pipeline.centerlines.endpoints.start_point`: an LPS point, if the automatic root lands in the wrong place.
- `pipeline.lobes.enabled`: to run on a subset of the lobes. The labels keep the five-lobe scale, and the vessels of an excluded lobe stay on the main right/left tier instead of becoming unclassified.

**Batch behaviour.**
- A failing patient is logged with its traceback, and the batch goes on.
- With `--jobs N` each patient logs only to its own `pipeline.log`.
- The console shows a progress line at the start, after each finished patient and every minute:

  ```
  [#########.....................] 3/10 30% | 1 failed | 4.2 min, ETA 9.8 min
  ```

## Visualizing results in 3D Slicer

Every `.vtk` file loads directly as a Model in 3D Slicer (or any VTK viewer). Colour it with **Display > Scalars > Active Scalar**, using the matching colour table from the repo root: load the CSV in the Colors module as "Categorical Labels".

| Surface (`branch_labeled_surface.vtk`) | Centerline (`anatomical_segments.vtk`) |
|---|---|
| ![Artery surface in 3D Slicer, coloured by AnatomicalSegmentPoint, with the right horizontal fissure and two lobe-segment surfaces](docs/images/screenshots/surfaces_artery.png) | ![Artery centerline in 3D Slicer, coloured by AnatomicalSegmentPoint, with the right horizontal fissure and two lobe-segment surfaces](docs/images/screenshots/centerlines_artery.png) |

The artery tree of one patient, coloured by `AnatomicalSegmentPoint` with `ColorTableVessels_EN.csv`; the translobar vessels (red) cross the right horizontal fissure.

The files of one structure, in `final_export_<structure>/`:

| File | What it is | Key scalars | Colour table |
|---|---|---|---|
| `anatomical_segments.vtk` | the labelled **centerline** | `AnatomicalSegment(Point)`, `CrossingType(Point)`, `LobeLabel(Point)` | [`ColorTableVessels_EN.csv`](ColorTableVessels_EN.csv), [`ColorTableCrossings_EN.csv`](ColorTableCrossings_EN.csv), [`ColorTableLobeLabel_EN.csv`](ColorTableLobeLabel_EN.csv) |
| `branch_labeled_surface.vtk` | the whole **vessel surface** | the same, plus `GroupId`, `Generation`, `Length`, `AverageRadius` | the same |
| `clipped_surface.vtk` | the surface **cut to N generations** | the same as `branch_labeled_surface.vtk` | the same |
| `cut_centerline.vtk` | the centerline cut to N generations | `GroupId`, `Generation` | any |
| `supporting_files/04_voronoi.vtk` | VMTK's Voronoi diagram of the vessel | `Radius` (inscribed sphere), `CostFunctionArray` | any |

Once per patient, in the surfaces folder:
- `lobe_segments.vtk` has `LobeSegment_Vein/_Artery/_Airway`, `FissureContact`, `Fissure`;
- `lobe_fissures.vtk` has the fissure sheets alone.

Their colour table is [`ColorTableLobesFissures_EN.csv`](ColorTableLobesFissures_EN.csv).

**Use the `...Point` arrays for the most precise view.** `AnatomicalSegmentPoint` is resolved per centerline point, not per branch, so a boundary (a lobe entry, the start of a crossing) shows where it happens instead of painting a whole branch one colour.

## Repository layout

```
VeScan-vmtk/
├── main_vmtk.py                   # the CLI: python main_vmtk.py --config config.json
├── vescan_vmtk/
│   ├── main.py                    # patients, batch, --jobs, progress
│   ├── orchestrator.py            # one patient: patient-level stages, then each structure
│   ├── config.py                  # typed schema of the JSON config (defaults = standard values)
│   ├── paths.py                   # every output path, defined once
│   ├── log.py  io.py              # logging; JSON, images, Slicer markups
│   ├── volume.py                  # mask reading and CT geometry
│   ├── surface.py                 # VTK surface utilities shared by the stages
│   ├── group_tree.py              # the group graph of the topology JSON
│   ├── centerline_distance.py     # VMTK's radius-weighted nearest segment, in numpy
│   ├── lobes.py  threads.py       # lobe order/names/sides; threads per process
│   └── stages/
│       ├── surfaces/              # convert, preprocess, lobe_segments
│       ├── centerlines/           # endpoints, network, centerline, tree, topology (VMTK)
│       ├── anatomy/               # reachability, segments, crossings, labels, statistics
│       ├── surface_labels/        # transfer
│       └── clip/                  # cut, clip_surface
├── configs/vmtk/example.json      # every key, standard values
├── tests/vmtk/                    # pytest suite (synthetic surfaces, VMTK on a Y tube)
├── docs/                        # one page per stage (surfaces, centerlines, anatomy, surface_labels, clip)
├── docs/images/                  # logo, 3D Slicer screenshots
├── statistics_scripts/                         # crossing statistics, centerline comparison and plots (see its README)
├── ColorTable*_EN.csv             # Slicer colour tables
├── BUILD_GUIDE.md                 # building VMTK with Python wrapping
└── pyproject.toml
```

## The pipeline in detail

Five stages, run in this order. Each page describes the stage's method, inputs, outputs and parameters:

| Stage | What it does | Page |
|---|---|---|
| `surfaces` | masks → closed surfaces; lobe mesh and fissures; the vessel surface decimated to N points | [surfaces](docs/surfaces.md) |
| `centerlines` | endpoints → (network) → `vtkvmtkPolyDataCenterlines` → branch split → groups and `05_` files | [centerlines](docs/centerlines.md) |
| `anatomy` | lobes reached by each group; anatomical segment per group and per point; crossing vessels; statistics | [anatomy](docs/anatomy.md) |
| `surface_labels` | the centerline's labels onto the whole surface | [surface_labels](docs/surface_labels.md) |
| `clip` | cut the tree at N generations, clip the labelled surface there | [clip](docs/clip.md) |

Outputs:

```
surfaces_root_dir[/<patient>]/                 once per patient (stage surfaces)
    lung_*_lobe_*.vtk  lobe_segments.vtk  lobe_segments.json  lobe_fissures.vtk
    <first class>.vtk                          raw surface of each structure
results_root_dir[/<patient>]/
    pipeline.log  patient_summary.json
    final_export_<structure>/
        anatomical_segments.vtk  branch_labeled_surface.vtk  clipped_surface.vtk  cut_centerline.vtk
        statistics.json  statistics.csv        the crossing vessels
        run_summary.json                       parameters, counts, per-stage results, timings, software
        supporting_files/                      read by the later stages
            01_preprocessed.vtk  04_voronoi.vtk  05_branch_tree.vtk  05_branch_tree_topology.json
            06_cut_points.mrk.json
            debug/                             only with pipeline.debug_files
```

## main_vmtk.py and the vescan_vmtk package

- **`main_vmtk.py`** (repo root) calls `vescan_vmtk.main.main()`, which:
  - reads the config and finds the patients;
  - runs them one after the other, or `--jobs` at a time, each in its own process;
  - shares the CPU between the processes: each gets the container's CPU quota divided by N threads, a Jupyter server can show 128 cores and allow 16;
  - logs each patient to its own `pipeline.log`.
- **`orchestrator.py`**:
  - for each patient, runs the patient-level stages once (the lobes), then, for each structure, loads its masks;
  - runs the enabled stages in order;
  - writes `run_summary.json` and `patient_summary.json`.
- **`config.py`** is the typed schema (dataclasses) the JSON is parsed into. **`paths.py`** is the only place where file names and folders are defined.
- **A stage** is a package `vescan_vmtk/stages/<name>/` whose `__init__.py` has `run_patient(pctx, cfg)` (once per patient) and/or `run(ctx, cfg)` (per structure), with `cfg` its own `pipeline.<name>` section. A stage can be switched off and re-run alone on an existing results folder: it reads the previous stages' files from disk.
- **Everything runs in-process**: VMTK is called through its Python wrapping, not as a subprocess, so the pipeline must run in the environment where VMTK is installed.

## Important conventions

- **LPS / RAS**:
  - Surfaces and markups are written in LPS (`SPACE=LPS` on the second line of the `.vtk`, `"coordinateSystem": "LPS"` in `.mrk.json`), as 3D Slicer exports them.
  - The endpoints are computed in RAS internally, the space of Slicer's scene, because the automatic seeds depend on it, and written back in LPS.
- **`.vtk`, not `.stl`**: STL stores float32 coordinates with no connectivity, and rebuilding it can split a mesh.
- **`GroupIds` vs `GroupId`**: `05_branch_tree.vtk` carries both.
  - VMTK's own `GroupIds` (with an s), plus `CenterlineIds`, `TractIds` and `Blanking`, come from `vtkvmtkCenterlineBranchExtractor`.
  - The friendly `GroupId` / `IsBifurcation` / `Generation` / `Length` / `AverageRadius` are added on top, and every later stage reads them.
- **A bifurcation is a zone**: the stretch where the inscribed spheres of the branches overlap, as VMTK defines it.
- **Computational cost**: the slowest step is `vtkvmtkCenterlineBranchExtractor`, minutes on a dense tree. It runs once per structure.
- **Labels**: the values are VeScan's (see the [anatomy](docs/anatomy.md) page), and the names are those of the `_EN` colour tables.
