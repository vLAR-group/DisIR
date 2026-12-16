"""Run DisIR on a set of preprocessed 3D brain MRI volumes."""

import argparse
import pickle
import re
from pathlib import Path

import numpy as np

from train_test import train
from Utils import load_nii

# fmt: off
LABELS = {
    'IXI': [2, 3, 4, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 28, 31, 41,
            42, 43, 46, 47, 49, 50, 51, 52, 53, 54, 60, 63],
    'OASIS': list(range(1, 36)),
    'LPBA': [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 41, 42,
             43, 44, 45, 46, 47, 48, 49, 50, 61, 62, 63, 64, 65, 66, 67, 68,
             81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 101, 102, 121,
             122, 161, 162, 163, 164, 165, 166, 181, 182],
}
# fmt: on


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run pairwise DisIR registration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", choices=LABELS, default="IXI", help="input dataset")
    parser.add_argument(
        "--data-dir", type=Path, help="dataset root, using the bundled demo for IXI if omitted"
    )
    parser.add_argument(
        "--sparse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="sample coordinates near the foreground and mask evaluation outside the ROI",
    )
    parser.add_argument(
        "--downsample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evaluate the coordinate network on a coarser grid",
    )
    parser.add_argument(
        "--downsample-rate",
        "--downsample_rate",
        type=int,
        default=2,
        help="grid reduction factor per axis",
    )
    parser.add_argument("--output-dir", "--output_dir", type=Path, help="results directory")
    parser.add_argument(
        "--save-jacobian-maps", action="store_true", help="save a determinant volume for each pair"
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="compute device")
    parser.add_argument("--seed", type=int, default=1357, help="initialization seed per pair")
    parser.add_argument(
        "--T", type=int, default=0, help="scaling-and-squaring steps (0: direct displacement)"
    )
    parser.add_argument("--epochs", type=int, default=300, help="optimization iterations per pair")
    parser.add_argument(
        "--num-layers",
        "--num_layers",
        type=int,
        default=3,
        help="hidden sine layers following the input sine layer",
    )
    parser.add_argument(
        "--num-feature", "--num_feature", type=int, default=512, help="width of each sine layer"
    )
    parser.add_argument(
        "--num-int", "--num_int", type=int, default=9, help="intensity LNCC window size"
    )
    parser.add_argument(
        "--num-dis", "--num_dis", type=int, default=7, help="distance LNCC window size"
    )
    parser.add_argument("--omega", type=float, default=30, help="SIREN frequency factor")
    parser.add_argument(
        "--weight-sim", "--weight_sim", type=float, default=1.0, help="intensity similarity weight"
    )
    parser.add_argument(
        "--weight-jac", "--weight_jac", type=float, default=10.0, help="negative Jacobian weight"
    )
    parser.add_argument(
        "--weight-smooth", "--weight_smooth", type=float, default=1.0, help="smoothness weight"
    )
    parser.add_argument(
        "--weight-dis",
        "--weight_dis",
        type=float,
        default=0.1,
        help="distance consistency weight (0 disables DC)",
    )

    args = parser.parse_args(argv)
    if args.T < 0:
        parser.error("--T must be nonnegative")
    if args.num_layers < 0 or args.num_feature < 1 or args.omega <= 0:
        parser.error(
            "--num-layers must be nonnegative and --num-feature and --omega must be positive"
        )
    if args.weight_dis < 0:
        parser.error("--weight-dis must be nonnegative")
    if args.epochs < 1 or args.downsample_rate < 1:
        parser.error("--epochs and --downsample-rate must be positive")
    if any(window < 1 or window % 2 == 0 for window in (args.num_int, args.num_dis)):
        parser.error("LNCC window sizes must be positive odd integers")
    if args.data != "IXI" and args.data_dir is None:
        parser.error(f"--data-dir is required for {args.data}")
    return args


def lpba_subjects(directory):
    subjects = {}
    for file in sorted(directory.glob("*.nii.gz")):
        subject = re.match(r"(s[0-9]+)[._-]", file.name, flags=re.IGNORECASE)
        key = subject[1].lower() if subject else file.name
        if key in subjects:
            raise ValueError(f"Multiple files for {key} in {directory}")
        subjects[key] = file
    return subjects


def dataset_cases(dataset, root):
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    if dataset == "IXI":
        cases = sorted(root.glob("*.pkl"))
    elif dataset == "OASIS":
        cases = []
        for subject in sorted(root.iterdir()):
            if not subject.is_dir():
                continue
            image, label = subject / "aligned_norm.nii.gz", subject / "aligned_seg35.nii.gz"
            if not image.is_file() or not label.is_file():
                raise ValueError(f"Missing OASIS image or label in {subject}")
            cases.append((image, label))
    else:
        images = lpba_subjects(root / "delineation_l_norm")
        labels = lpba_subjects(root / "LPBA40" / "label")
        if images.keys() != labels.keys():
            raise ValueError("LPBA40 image and label subject IDs do not match.")
        if len(images) < 10:
            raise ValueError("Expected at least 10 paired LPBA40 subjects.")
        cases = [(images[key], labels[key]) for key in sorted(images, reverse=True)[:10]]

    if len(cases) < 2:
        raise ValueError(f"Expected at least two {dataset} subjects in {root}.")
    return cases


def load_subject(case):
    if isinstance(case, tuple):
        image, label = (load_nii(path) for path in case)
    else:
        with case.open("rb") as file:
            image, label = pickle.load(file)

    image = np.asarray(image, dtype=np.float32)
    peak = image.max()
    if not np.isfinite(image).all() or peak <= 0:
        raise ValueError(f"Expected a finite image with a positive maximum: {case}")
    return image / peak, np.asarray(label)


def subject_name(case, dataset):
    if dataset == "OASIS":
        return case[0].parent.name
    return case[0].name if isinstance(case, tuple) else case.name


def main(args):
    root = args.data_dir or Path(__file__).resolve().parent / "IXI_demo"
    cases = dataset_cases(args.data, root)
    labels = LABELS[args.data]
    output_dir = args.output_dir or Path(f"{args.data}_output")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "setting.txt").write_text(
        "\n".join(f"{key}: {value}" for key, value in vars(args).items())
        + f"\nresolved_data_dir: {root.resolve()}\n",
        encoding="utf-8",
    )
    if args.save_jacobian_maps:
        (output_dir / "jacobian").mkdir(exist_ok=True)

    dice_history, loss_history, elapsed, stats = [], [], [], []
    jacobian_files = []
    fixed_names, moving_names = [], []
    for i, fixed_case in enumerate(cases):
        moving_case = cases[(i + 1) % len(cases)]
        fixed_name = subject_name(fixed_case, args.data)
        moving_name = subject_name(moving_case, args.data)
        print(f"Pair {i + 1}/{len(cases)}: {moving_name} -> {fixed_name}")
        fixed, fixed_label = load_subject(fixed_case)
        moving, moving_label = load_subject(moving_case)
        _, _, jacobian, scores, losses, seconds, jacobian_stats = train(
            (fixed, moving), (fixed_label, moving_label), labels, args
        )
        fixed_names.append(fixed_name)
        moving_names.append(moving_name)
        dice_history.append(scores)
        loss_history.append(losses)
        elapsed.append(seconds)
        stats.append(jacobian_stats)
        if args.save_jacobian_maps:
            filename = f"jacobian/pair_{i:04d}.npy"
            np.save(output_dir / filename, jacobian)
            jacobian_files.append(filename)

    np.savez(
        output_dir / "result.npz",
        labels=np.asarray(labels),
        dice=np.asarray(dice_history),
        loss=np.asarray(loss_history),
        time=np.asarray(elapsed),
        bg_grad=np.asarray(stats),
        fixed=np.asarray(fixed_names),
        moving=np.asarray(moving_names),
        jacobian_files=np.asarray(jacobian_files, dtype=str),
    )
    print(f"Results saved to {output_dir / 'result.npz'}")


if __name__ == "__main__":
    try:
        main(parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"DisIR: {error}") from error
