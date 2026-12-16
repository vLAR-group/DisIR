"""Optimize one coordinate network per moving/fixed image pair."""

import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from Loss import (
    NCC,
    jacobian_determinant,
    jacobian_stats,
    negative_jacobian_loss,
    smoothness_loss,
)
from model import Siren
from Utils import dice, generate_grid3D_tensor


def fill_3d_holes(volume, iterations=3):
    """Close small gaps in the binary sampling region."""
    structure = ndimage.iterate_structure(ndimage.generate_binary_structure(3, 2), 2)
    for _ in range(iterations):
        volume = ndimage.binary_closing(volume, structure=structure)
    return volume


def setup_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True


def warp(volume, coordinates, mode="bilinear"):
    """Sample a volume using coordinates in spatial-axis order (D, H, W)."""
    return F.grid_sample(volume, coordinates[..., [2, 1, 0]], mode=mode, align_corners=True)


def predict_deformation(model, grid, full_grid, coarse_shape, steps, sample_indices):
    """Upsample the coarse field and optionally integrate it by scaling and squaring."""
    if sample_indices is None:
        field, _ = model(grid)
    else:
        values, _ = model(grid[:, sample_indices, :])
        field = grid.new_zeros(grid.shape)
        field[:, sample_indices, :] = values

    field = field.transpose(1, 2).reshape(1, 3, *coarse_shape)
    displacement = 0.1 * warp(field, full_grid) / (2.0**steps)
    for _ in range(steps):
        coordinates = full_grid + displacement.movedim(1, -1)
        displacement = displacement + warp(displacement, coordinates)
    return full_grid + displacement.movedim(1, -1), field


def roi_indices(moving, fixed, factor):
    """Return sampling indices, then excluded indices for coarse and full grids."""
    if factor > 1:
        kernel, padding = 8, 3
    else:
        kernel, padding = 3, 1
    dilation = moving.new_ones((1, 1, kernel, kernel, kernel))
    moving_region = F.conv3d(moving, dilation, stride=factor, padding=padding) > 0
    fixed_region = F.conv3d(fixed, dilation, stride=factor, padding=padding) > 0
    region = moving_region | fixed_region
    filled = fill_3d_holes(region[0, 0].detach().cpu().numpy())
    region = region | torch.from_numpy(filled).to(region.device)[None, None]

    cross = moving.new_zeros((3, 3, 3))
    cross[1, 1, :] = 1
    cross[1, :, 1] = 1
    cross[:, 1, 1] = 1
    interior = F.conv3d(region.to(moving.dtype), cross[None, None], padding=1) > 3
    full_interior = interior
    for axis in (2, 3, 4):
        full_interior = full_interior.repeat_interleave(factor, dim=axis)
    return (
        region.flatten().nonzero(as_tuple=True)[0],
        (~interior.flatten()).nonzero(as_tuple=True)[0],
        (~full_interior.flatten()).nonzero(as_tuple=True)[0],
    )


def reference_fields(grid, dataset):
    # The corner anchors are at twice the radius of the normalized grid.
    corners = (
        (-2, -2, -2),
        (2, 2, 2),
        (2, -2, -2),
        (-2, 2, -2),
        (-2, -2, 2),
        (2, 2, -2),
        (2, -2, 2),
        (-2, 2, 2),
    )
    if dataset == "LPBA":
        corners = tuple(corners[i] for i in (0, 3, 7, 4, 2, 5, 1, 6))
    fields = []
    for anchor in (*corners, (0, 0, 0)):
        distance = (grid - grid.new_tensor(anchor)).square().sum(dim=-1).sqrt()
        fields.append(1 - distance / distance.max())
    return torch.stack(fields, dim=1)


def train(img, seg, label, args):
    """Register the moving image to the fixed image. Labels are used only for Dice."""
    setup_seed(args.seed)
    device = torch.device(getattr(args, "device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install a CUDA build of PyTorch or use --device cpu."
        )

    steps = int(args.T)
    if steps != args.T or steps < 0:
        raise ValueError("The integration step count must be a nonnegative integer.")
    if args.epochs < 1:
        raise ValueError("The iteration count must be positive.")
    factor = args.downsample_rate if args.downsample else 1
    shape = img[0].shape
    if len(shape) != 3 or any(array.shape != shape for array in (*img, *seg)):
        raise ValueError("Fixed and moving images and labels must have matching 3D shapes.")
    if factor < 1 or any(size % factor or size // factor < 2 for size in shape):
        raise ValueError(
            "Image axes must be divisible by the downsample rate with at least two samples per axis."
        )
    mlp = Siren(
        in_features=3,
        out_features=3,
        hidden_features=args.num_feature,
        hidden_layers=args.num_layers,
        outermost_linear=True,
        first_omega_0=args.omega,
        hidden_omega_0=args.omega,
    ).to(device)
    optimizer = torch.optim.Adam(lr=1e-4, params=mlp.parameters(), amsgrad=True)
    intensity_ncc = NCC(win=args.num_int, sgn=False)
    distance_ncc = NCC(win=args.num_dis, sgn=False)

    im_f, im_m = (
        torch.as_tensor(image, device=device, dtype=torch.float32)[None, None] for image in img
    )
    seg_f = seg[0]
    seg_m = torch.as_tensor(seg[1], device=device, dtype=torch.float32)[None, None]
    full_grid = generate_grid3D_tensor(shape, factor=1, sq=False).unsqueeze(0).to(device)
    coarse_shape = tuple(size // factor for size in shape)
    coarse_grid = generate_grid3D_tensor(shape, factor=factor).unsqueeze(0).to(device)
    coarse_grid_volume = coarse_grid.reshape(1, *coarse_shape, 3)
    coarse_slice = (slice(None),) + (slice(None, None, factor),) * 3

    sample_indices, outside_coarse, outside_full = None, [], []
    if args.sparse:
        sample_indices, outside_coarse, outside_full = roi_indices(im_m, im_f, factor)
        if sample_indices.numel() == 0:
            raise ValueError("The image pair contains no voxels in the sampling region.")
    distances = reference_fields(full_grid, args.data) if args.weight_dis > 0 else None

    initial_dice = dice(seg[1], seg_f, label).mean()
    print(f"Initial mean Dice across {len(label)} structures: {initial_dice:.4f}")
    start = time.perf_counter()
    dice_history, loss_history = [], []

    for i in range(args.epochs):
        deformation, field = predict_deformation(
            mlp, coarse_grid, full_grid, coarse_shape, steps, sample_indices
        )
        im_warped = warp(im_m, deformation)
        loss_intensity = intensity_ncc(im_warped, im_f, outside_full)
        loss_dis = im_f.new_zeros(())
        if distances is not None:
            warped_distances = warp(distances, deformation)
            for channel in range(distances.shape[1]):
                loss_dis = loss_dis + distance_ncc(
                    warped_distances[:, channel : channel + 1],
                    distances[:, channel : channel + 1],
                    outside_full,
                )

        if steps:
            coarse_deformation = deformation[coarse_slice]
            smooth_field = (coarse_deformation - full_grid[coarse_slice]).movedim(-1, 1)
        else:
            coarse_deformation = coarse_grid_volume + 0.1 * field.movedim(1, -1)
            smooth_field = field
        loss_jac = negative_jacobian_loss(coarse_deformation, outside_coarse)
        loss_smooth = smoothness_loss(smooth_field, outside_coarse)
        loss = (
            args.weight_sim * loss_intensity
            + args.weight_dis * loss_dis
            + args.weight_jac * loss_jac
            + args.weight_smooth * loss_smooth
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        final_iteration = i + 1 == args.epochs
        if i == 0 or (i + 1) % 20 == 0 or final_iteration:
            with torch.no_grad():
                # Recompute the returned warp after the last optimizer update.
                if final_iteration:
                    deformation, _ = predict_deformation(
                        mlp, coarse_grid, full_grid, coarse_shape, steps, sample_indices
                    )
                    im_warped = warp(im_m, deformation)
                seg_warped = warp(seg_m, deformation, mode="nearest")
                jacobian = jacobian_determinant(deformation, outside_full)
                neg_fraction, jac_mean, jac_std = jacobian_stats(jacobian)
                scores = dice(seg_warped[0, 0].cpu().numpy(), seg_f, label)
                dice_history.append(scores)
                loss_history.append(
                    [
                        loss_intensity.item(),
                        loss_jac.item(),
                        loss_smooth.item(),
                        neg_fraction.item(),
                        loss_dis.item(),
                    ]
                )
            print(
                f"Iteration {i + 1}: intensity {loss_intensity.item():.3e}, "
                f"DC {loss_dis.item():.3e}, Dice {scores.mean():.4f}, "
                f"folded voxels {100 * neg_fraction.item():.4f}%"
            )

    elapsed = time.perf_counter() - start
    stats = np.array([neg_fraction.item(), jac_mean.item(), jac_std.item()])
    return (
        im_warped[0, 0].cpu().numpy(),
        seg_warped[0, 0].cpu().numpy(),
        jacobian.cpu().numpy(),
        np.array(dice_history),
        loss_history,
        elapsed,
        stats,
    )
