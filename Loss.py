"""Local similarity, deformation penalties and full-volume folding statistics."""

import torch
import torch.nn.functional as F


class NCC(torch.nn.Module):
    """Squared local normalized cross-correlation loss on a 3D volume."""

    def __init__(self, win=9, eps=1e-5, sgn=False, return_all=False, alpha=1.0):
        super().__init__()
        self.eps = eps
        self.win = win
        self.sgn = sgn
        self.return_all = return_all
        self.alpha = alpha

    @staticmethod
    def window_sum_cs3D(volume, win_size):
        """Compute zero-padded window sums by differencing a 3D prefix sum."""
        radius = win_size // 2
        padded = F.pad(volume, [radius + 1, radius] * 3)
        sums = padded.cumsum(2).cumsum(3).cumsum(4)
        lo, hi = slice(None, -win_size), slice(win_size, None)
        return (
            sums[:, :, hi, hi, hi]
            - sums[:, :, hi, hi, lo]
            - sums[:, :, hi, lo, hi]
            - sums[:, :, lo, hi, hi]
            + sums[:, :, hi, lo, lo]
            + sums[:, :, lo, hi, lo]
            + sums[:, :, lo, lo, hi]
            - sums[:, :, lo, lo, lo]
        )

    def forward(self, I, J, idx=None, is_dis=False):
        """Average over the full grid, with zero contribution from excluded indices."""
        # The legacy is_dis argument has no effect on either similarity term.
        source, target = I.double(), J.double()
        sum_x = self.window_sum_cs3D(source, self.win)
        sum_y = self.window_sum_cs3D(target, self.win)
        sum_xx = self.window_sum_cs3D(source * source, self.win)
        sum_yy = self.window_sum_cs3D(target * target, self.win)
        sum_xy = self.window_sum_cs3D(source * target, self.win)

        n = self.win**3
        mean_x, mean_y = sum_x / n, sum_y / n
        cross = sum_xy - mean_y * sum_x - mean_x * sum_y + mean_x * mean_y * n
        var_x = sum_xx - 2 * mean_x * sum_x + mean_x * mean_x * n
        var_y = sum_yy - 2 * mean_y * sum_y + mean_y * mean_y * n
        score = cross * cross / (var_x * var_y + self.eps)
        if self.sgn:
            score = score * torch.sign(cross)

        # In a nearly constant window, penalize variation in the other image.
        score = score.flatten()
        var_x, var_y = var_x.flatten(), var_y.flatten()
        flat_y = var_y < 1e-4
        score[flat_y] = 1 - var_x[flat_y]
        flat_x = var_x < 1e-4
        score[flat_x] = 1 - var_y[flat_x]
        if idx is not None:
            score[idx.flatten() if torch.is_tensor(idx) else idx] = 1
        if self.return_all:
            return 1 - score
        if self.alpha < 1:
            score[score >= self.alpha] = 1
        return (1 - score).mean().float()


def jacobian_determinant(J, idx):
    """Forward differences on a single normalized (D, H, W) deformation grid."""
    shape = J.shape[1:4]
    # Convert normalized coordinates to voxel units for align_corners=True.
    grid = J * ((J.new_tensor(shape) - 1) * 0.5)
    dx = grid[:, 1:, :-1, :-1] - grid[:, :-1, :-1, :-1]
    dy = grid[:, :-1, 1:, :-1] - grid[:, :-1, :-1, :-1]
    dz = grid[:, :-1, :-1, 1:] - grid[:, :-1, :-1, :-1]
    det = (
        dx[..., 0] * (dy[..., 1] * dz[..., 2] - dy[..., 2] * dz[..., 1])
        - dx[..., 1] * (dy[..., 0] * dz[..., 2] - dy[..., 2] * dz[..., 0])
        + dx[..., 2] * (dy[..., 0] * dz[..., 1] - dy[..., 1] * dz[..., 0])
    )
    # Outer faces without a forward neighbor and excluded voxels count as nonfolded.
    result = J.new_ones(shape)
    result[:-1, :-1, :-1] = det[0]
    result.view(-1)[idx] = 1
    return result


def jacobian_stats(Jdet):
    """Return the negative fraction, mean absolute determinant and its sample std."""
    values = Jdet.flatten().float()
    magnitude = values.abs()
    return (values < 0).float().mean(), magnitude.mean(), magnitude.std()


def negative_jacobian_loss(J, idx, ww=None):
    penalty = F.relu(-jacobian_determinant(J, idx))
    if ww is not None:
        penalty = penalty * ww
    return penalty.mean()


def smoothness_loss(df, idx):
    """Mean squared differences between neighboring displacement vectors."""
    differences = (
        (df[:, :, 1:, 1:, 1:] - df[:, :, :-1, 1:, 1:]) ** 2
        + (df[:, :, 1:, 1:, 1:] - df[:, :, 1:, :-1, 1:]) ** 2
        + (df[:, :, 1:, 1:, 1:] - df[:, :, 1:, 1:, :-1]) ** 2
    )
    penalty = df.new_zeros(df.shape[2:])
    penalty[1:, 1:, 1:] = differences[0].mean(0)
    penalty.view(-1)[idx] = 0
    return penalty.mean()


# Keep old imports working for existing evaluation scripts.
JacboianDet = jacobian_determinant
neg_Jdet_loss = negative_jacobian_loss
smoothloss_loss = smoothness_loss


def neg_Jdet(J, idx):
    return jacobian_stats(jacobian_determinant(J, idx))
