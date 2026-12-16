"""Exercise the IXI input pipeline on two generated volumes, without subject data."""

import pickle
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from eval_IXI import LABELS, main, parse_args


def make_phantom():
    """Build a grid of 30 labeled spheres using the evaluation label IDs."""
    z, y, x = np.ogrid[:20, :24, :36]
    image = np.zeros((20, 24, 36), dtype=np.float32)
    labels = np.zeros_like(image, dtype=np.int16)
    centers = product((6, 13), (5, 11, 17), (5, 11, 17, 23, 29))
    for label, (a, b, c) in zip(LABELS["IXI"], centers, strict=True):
        r2 = (z - a) ** 2 + (y - b) ** 2 + (x - c) ** 2
        sphere = r2 <= 6
        labels[sphere] = label
        image[sphere] = 1 - r2[sphere] / 8
    return image, labels


if __name__ == "__main__":
    image, labels = make_phantom()
    with TemporaryDirectory() as root:
        for shift in (0, 1):
            pair = tuple(np.roll(v, shift, axis=2) for v in (image, labels))
            with (Path(root) / f"phantom_{shift}.pkl").open("wb") as stream:
                pickle.dump(pair, stream)
        main(
            parse_args(
                [
                    "--device",
                    "cpu",
                    "--epochs",
                    "3",
                    "--num-feature",
                    "16",
                    "--T",
                    "7",
                    "--data-dir",
                    root,
                    "--output-dir",
                    "output/synthetic",
                ]
            )
        )
