"""Image geometry and mask reading (SimpleITK): what the surfaces stage needs to turn a mask into
a closed surface in LPS. Arrays are in SimpleITK's (z,y,x) order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Geometry:
    spacing: np.ndarray                                                   # mm, order (z,y,x)
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))       # LPS
    direction: np.ndarray = field(default_factory=lambda: np.eye(3))     # as SimpleITK


def load_reference(path):
    """Geometry and array (z,y,x) of an image (CT or segmentation) via SimpleITK."""
    import SimpleITK as sitk
    img = sitk.ReadImage(str(path))
    geom = Geometry(np.array(img.GetSpacing(), float)[::-1],
                    np.array(img.GetOrigin(), float),
                    np.array(img.GetDirection(), float).reshape(3, 3))
    return geom, sitk.GetArrayFromImage(img)


def load_mask_union(patient_dir, names):
    """(Geometry, union of the masks <name>.nii.gz) of one structure, on the CT grid."""
    geom, mask = load_reference(patient_dir / f"{names[0]}.nii.gz")
    for name in names[1:]:
        mask = mask | load_reference(patient_dir / f"{name}.nii.gz")[1]
    return geom, mask
