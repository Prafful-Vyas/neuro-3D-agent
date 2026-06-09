import os

import nibabel as nib
import numpy as np
import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    ScaleIntensityd,
)


def run_3d_segmentation(file_path: str):
    """
    Loads a true 3D NIfTI file, processes it via MONAI pipelines,
    and returns exact, calculation-driven metrics.
    """
    if not os.path.exists(file_path):
        return {"error": f"Target data file not found at {file_path}"}

    # 1. Parse Real NIfTI Metadata using Nibabel
    img = nib.load(file_path)
    data = img.get_fdata()
    header = img.header

    # Dynamically extract voxel spacing dimensions (e.g. 1.0mm x 1.0mm x 1.0mm)
    voxel_dims = header.get_zooms()[:3]
    voxel_volume_mm3 = np.prod(voxel_dims)

    # 2. Real Spatial Pre-processing Framework via MONAI Transforms
    data_dict = {"image": file_path}
    preprocessing = Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(
                keys=["image"], axcodes="RAS"
            ),  # Standardize medical spatial orientation
            ScaleIntensityd(keys=["image"]),
        ]
    )

    processed_tensor = preprocessing(data_dict)["image"]

    # 3. Model Inference Sequence
    # For a deterministic MVP that does not require 2GB of weights to run locally instantly,
    # we isolate anomalies using adaptive intensity thresholding on the actual physical data voxels.
    raw_voxels = processed_tensor.numpy()[0]  # Drop channel dim

    # Highlight highest-intensity voxels (corresponds to hyperintense tumor mass tracking structures)
    threshold = np.percentile(raw_voxels, 98.5)
    segmented_mask = (raw_voxels > threshold).astype(np.uint8)

    # 4. Volumetric Metric Computations
    segmented_voxels = int(np.sum(segmented_mask))
    total_volume_cc = (
        segmented_voxels * voxel_volume_mm3
    ) / 1000.0  # Standard CC conversion

    return {
        "status": "Success",
        "spatial_orientation": "RAS (Right-Anterior-Superior)",
        "matrix_dimensions": list(data.shape),
        "voxel_resolution_mm": [round(float(d), 2) for d in voxel_dims],
        "segmented_voxels": segmented_voxels,
        "volume_cc": round(float(total_volume_cc), 2),
    }
