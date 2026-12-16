"""Volume I/O, coordinate grids and per-structure evaluation."""

import nibabel as nib
import numpy as np
import torch


def load_nii(path):
    return nib.load(path).get_fdata()


def save_nii(img, savename):
    nib.save(nib.Nifti1Image(img, np.eye(4)), savename)


def generate_grid3D_tensor(shape, factor=2, sq=True):
    """Return normalized (D, H, W) coordinates as a point list or a 3D lattice."""
    axes = [torch.linspace(-1.0, 1.0, size // factor) for size in shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return grid.reshape(-1, 3) if sq else grid


def dice(array1, array2, labels):
    """Compute per-label Dice, scoring labels missing from both volumes as zero."""
    scores = np.zeros(len(labels))
    for index, label in enumerate(labels):
        a, b = array1 == label, array2 == label
        count = a.sum() + b.sum()
        if count:
            scores[index] = 2 * np.logical_and(a, b).sum() / count
    return scores
