"""Pipeline stages, one per subfolder, run in orchestrator.STAGES order.
Each exposes run_patient(pctx, cfg) (once per patient) and/or run(ctx, cfg) (per structure),
with cfg its own pipeline.<name> config section; the returned dict goes into the summary.

    surfaces        surfaces from the masks: lobes + fissures, vessels, 01_preprocessed.vtk
    centerlines     VMTK endpoints, network, centerlines, branch tree (02_-05_)
    anatomy         lobe reachability, anatomical segments, crossing statistics (09_, 10_, statistics)
    surface_labels  centerline labels onto the whole surface (branch_labeled_surface)
    clip            last: centerline cut after N generations and clip of the labelled surface
                    (cut_centerline, clipped_surface)
"""
