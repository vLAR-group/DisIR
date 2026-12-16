import contextlib
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

from eval_IXI import LABELS, dataset_cases, load_subject, main, parse_args
from Loss import NCC, jacobian_determinant, jacobian_stats
from train_test import predict_deformation, roi_indices, train
from Utils import generate_grid3D_tensor


class RegistrationTests(unittest.TestCase):
    def test_integrated_zero_displacement_is_identity(self):
        shape = (6, 8, 10)
        coarse_shape = tuple(size // 2 for size in shape)
        coarse = generate_grid3D_tensor(shape).unsqueeze(0)
        full = generate_grid3D_tensor(shape, factor=1, sq=False).unsqueeze(0)

        def zero_field(coordinates):
            return torch.zeros_like(coordinates), coordinates

        deformation, _ = predict_deformation(zero_field, coarse, full, coarse_shape, 3, None)
        torch.testing.assert_close(deformation, full, rtol=0, atol=0)
        jacobian = jacobian_determinant(deformation, [])
        torch.testing.assert_close(jacobian, torch.ones(shape))

    def test_sparse_integrated_run_uses_full_mask_and_reports_final_jacobian(self):
        shape = (16, 18, 20)
        fixed = np.zeros(shape, dtype=np.float32)
        fixed[3:6, 4:7, 5:8] = 1
        moving = np.roll(fixed, 1, axis=0)
        seg = (fixed.astype(np.int16), moving.astype(np.int16))

        _, outside_coarse, _ = roi_indices(
            torch.from_numpy(moving)[None, None],
            torch.from_numpy(fixed)[None, None],
            2,
        )
        coarse_shape = tuple(size // 2 for size in shape)
        excluded = np.zeros(coarse_shape, dtype=bool)
        excluded.flat[outside_coarse.numpy()] = True
        for axis in range(3):
            excluded = np.repeat(excluded, 2, axis=axis)
        expected = np.flatnonzero(excluded)
        self.assertGreater(expected[-1], np.prod(coarse_shape))

        args = parse_args(
            [
                "--device",
                "cpu",
                "--T",
                "3",
                "--epochs",
                "1",
                "--num-feature",
                "8",
                "--num-layers",
                "1",
                "--num-int",
                "5",
                "--num-dis",
                "3",
            ]
        )
        forward = NCC.forward
        distance_calls = []

        def capture_indices(ncc, source, target, indices):
            if ncc.win == 3:
                self.assertEqual(tuple(source.shape[2:]), shape)
                np.testing.assert_array_equal(indices.cpu().numpy(), expected)
                distance_calls.append(indices)
            return forward(ncc, source, target, indices)

        with (
            patch.object(NCC, "forward", capture_indices),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            warped, seg_warped, jacobian, scores, losses, _, stats = train(
                (fixed, moving), seg, [1], args
            )
        self.assertEqual(len(distance_calls), 9)
        self.assertEqual(warped.shape, seg_warped.shape)
        self.assertEqual(jacobian.shape, shape)
        self.assertEqual(scores.shape, (1, 1))
        self.assertTrue(np.isfinite(losses).all())
        self.assertAlmostEqual(stats[0], np.mean(jacobian < 0))
        np.testing.assert_array_equal(jacobian[excluded], 1)

    def test_fold_fraction_counts_masked_voxels_in_full_grid_denominator(self):
        shape = (4, 5, 6)
        grid = generate_grid3D_tensor(shape, factor=1, sq=False).unsqueeze(0)
        grid[..., 0] *= -1
        # Reflection gives determinant -1 wherever forward differences exist.
        jacobian = jacobian_determinant(grid, torch.tensor([0, 1]))
        expected = -torch.ones(shape)
        expected[-1] = 1
        expected[:, -1] = 1
        expected[:, :, -1] = 1
        expected[0, 0, :2] = 1
        torch.testing.assert_close(jacobian, expected)
        fraction, _, _ = jacobian_stats(jacobian)
        self.assertAlmostEqual(fraction.item(), (3 * 4 * 5 - 2) / (4 * 5 * 6))

    def test_local_sums_match_direct_convolution(self):
        x = torch.arange(4 * 5 * 6, dtype=torch.float64).reshape(1, 1, 4, 5, 6)
        kernel = x.new_ones((1, 1, 3, 3, 3))
        expected = torch.nn.functional.conv3d(x, kernel, padding=1)
        torch.testing.assert_close(NCC.window_sum_cs3D(x, 3), expected)

    def test_ixi_direct_run_saves_pair_metrics_and_maps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.zeros((8, 10, 12), dtype=np.float32)
            image[2:5, 3:7, 4:9] = 1
            for i in range(2):
                shifted = np.roll(image, i, axis=0)
                with (root / f"subject_{i}.pkl").open("wb") as file:
                    pickle.dump((shifted, 2 * shifted.astype(np.int16)), file)
            output = root / "results"
            args = parse_args(
                [
                    "--device",
                    "cpu",
                    "--data-dir",
                    str(root),
                    "--output-dir",
                    str(output),
                    "--epochs",
                    "2",
                    "--num-feature",
                    "8",
                    "--num-layers",
                    "1",
                    "--T",
                    "0",
                    "--weight-dis",
                    "0",
                    "--no-sparse",
                    "--no-downsample",
                    "--save-jacobian-maps",
                ]
            )
            with contextlib.redirect_stdout(io.StringIO()):
                main(args)
            self.assertTrue((output / "setting.txt").is_file())
            with np.load(output / "result.npz") as result:
                np.testing.assert_array_equal(result["fixed"], ["subject_0.pkl", "subject_1.pkl"])
                np.testing.assert_array_equal(result["moving"], result["fixed"][::-1])
                np.testing.assert_array_equal(result["labels"], LABELS["IXI"])
                self.assertEqual(result["dice"].shape, (2, 2, len(LABELS["IXI"])))
                self.assertTrue(np.isfinite(result["loss"]).all())
                np.testing.assert_array_equal(result["loss"][:, :, 4], 0)
                self.assertEqual(len(result["jacobian_files"]), 2)
                for filename, stats in zip(
                    result["jacobian_files"], result["bg_grad"], strict=True
                ):
                    jacobian = np.load(output / filename)
                    self.assertEqual(jacobian.shape, image.shape)
                    self.assertAlmostEqual(stats[0], (jacobian < 0).mean())

    def test_nifti_cases_load_the_matching_subject_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            volume = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)

            def write_pair(image, label, label_id):
                image.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                nib.save(nib.Nifti1Image(volume, np.eye(4)), image)
                nib.save(
                    nib.Nifti1Image(np.full(volume.shape, label_id, dtype=np.int16), np.eye(4)),
                    label,
                )

            for i in (1, 2):
                path = root / "oasis" / f"case_{i}"
                write_pair(path / "aligned_norm.nii.gz", path / "aligned_seg35.nii.gz", i)
            for i in range(1, 12):
                write_pair(
                    root / "lpba" / "delineation_l_norm" / f"S{i:02}_image.nii.gz",
                    root / "lpba" / "LPBA40" / "label" / f"s{i:02}_label.nii.gz",
                    i,
                )
            oasis_cases = dataset_cases("OASIS", root / "oasis")
            lpba_cases = dataset_cases("LPBA", root / "lpba")
            self.assertEqual(len(oasis_cases), 2)
            self.assertEqual(len(lpba_cases), 10)
            for case, label_id in ((oasis_cases[0], 1), (lpba_cases[0], 11), (lpba_cases[-1], 2)):
                image, label = load_subject(case)
                np.testing.assert_allclose(image, volume / volume.max())
                np.testing.assert_array_equal(label, label_id)


if __name__ == "__main__":
    unittest.main()
