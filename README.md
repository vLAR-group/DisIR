# DisIR

**Distance Consistency Regularization towards Diffeomorphic Image Registration**

Accepted at **[ACCV 2026](https://accv2026.org/conference-program/)** · Poster P2-19

Zhicheng Wang, Hongkang Song, Liang Xu, Xin Jin, Wenjun Zeng, Chen Xu, Yu Xin, Bo Yang

[Paper (CVF)](https://openaccess.thecvf.com/content/ACCV2026/html/Wang_Distance_Consistency_Regularization_towards_Diffeomorphic_Image_Registration_ACCV_2026_paper.html) · [PDF](https://openaccess.thecvf.com/content/ACCV2026/papers/Wang_Distance_Consistency_Regularization_towards_Diffeomorphic_Image_Registration_ACCV_2026_paper.pdf) · [Supplement](https://openaccess.thecvf.com/content/ACCV2026/supplemental/Wang_Distance_Consistency_Regularization_ACCV_2026_supplemental.pdf) · [BibTeX](./DisIR.bib) · [Quick start](#quick-start)

DisIR uses **distance consistency (DC)** to improve alignment and reduce folding in 3D image registration. It fits an implicit neural representation (INR) to each image pair independently. No pretrained weights or segmentation labels are needed for optimization. The evaluation script uses labels to report Dice scores.

![DisIR predicts a deformation from spatial coordinates and uses it to warp both the moving image and nine reference distance fields.](./assets/overview.png)

The DC term compares nine distance fields before and after warping. Each field contributes the voxel mean of one minus the squared local normalized cross-correlation (LNCC). The optimizer sums these nine terms and combines them with image similarity, smoothness and a penalty on negative Jacobian determinants.

## Quick start

### 1. Install

Run the following commands from a terminal with Conda installed. The example uses Python 3.10 and the PyTorch 2.4.0 CUDA 12.4 build for Linux or Windows.

~~~bash
git clone https://github.com/vLAR-group/DisIR.git
cd DisIR
conda create -n disir python=3.10 -y
conda activate disir
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
~~~

For a different CUDA build, use the [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v240). For CPU on Linux or Windows, replace `cu124` with `cpu`. On macOS, omit the `--index-url` option and its URL. Run the remaining commands as shown.

### 2. Check the installation

Run these tests from the repository root. They use small synthetic volumes on CPU and require no downloads after installation.

~~~bash
python -m unittest discover -s tests -v
python eval_IXI.py --help
~~~

### 3. Run a synthetic example

Run the following CPU example to register two small 3D phantoms in both directions. It creates the inputs in memory, uses a temporary directory and saves only the results. This example checks that the code runs. Its scores do not measure performance on real MRI.

~~~bash
python synthetic_demo.py
~~~

### 4. Register the bundled IXI images

[IXI_demo](./IXI_demo) contains two preprocessed brain MRI volumes with segmentation labels. The commands below register the pair in both directions. Use an NVIDIA GPU for full MRI volumes. CPU runs require `--device cpu` and can be slow and memory intensive.

For the full dataset, follow the [TransMorph IXI instructions](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/TransMorph_on_IXI.md) and add `--data-dir /path/to/IXI/Test`. Please see the [data credits and license](./IXI_demo/README.md) before using the images.

~~~bash
# INR + DC with direct displacement
python eval_IXI.py --data IXI --T 0 --output-dir output/ixi-inr-dc

# INR-diff + DC with scaling and squaring
python eval_IXI.py --data IXI --T 7 --output-dir output/ixi-inr-diff-dc

# Compare against INR-diff + DC with the same sampling and evaluation mask
python eval_IXI.py --data IXI --T 7 --weight-dis 0 --output-dir output/ixi-inr-diff-no-dc

# Dense INR-diff baseline with DC and object-centric sampling disabled
python eval_IXI.py --data IXI --T 7 --weight-dis 0 --no-sparse --output-dir output/ixi-inr-diff
~~~

Reproducing test-set averages requires the full evaluation data and the original pair selection. This runner covers brain MRI registration with INR and INR-diff. It does not include preprocessing, NODEO, HD95 or DIR-LAB lung CT evaluation.

| Option | Default | Meaning |
| --- | --- | --- |
| `--T` | `0` | Direct displacement at zero. Positive integers specify integration steps. The examples use seven. |
| `--epochs` | `300` | Optimizer updates per image pair |
| `--num-layers`, `--num-feature` | `3`, `512` | Three hidden sine layers after the input sine layer, with 512 units per sine layer and a linear output |
| `--downsample-rate` | `2` | Reduction factor along each coordinate axis. Use `--no-downsample` for the full grid. |
| `--num-int`, `--num-dis` | `9`, `7` | Odd LNCC window widths for image intensity and distance fields |
| `--weight-dis` | `0.1` | Set to zero to disable DC while keeping the sampling strategy unchanged. |
| `--sparse` | enabled | Sample near the foreground. Use `--no-sparse` for dense sampling. This also changes the evaluation mask. |

## Use your own data

Provide preprocessed 3D images and matching integer labels on a common voxel grid. Each axis must be divisible by the downsampling factor and retain at least two samples. The loader normalizes each image by its positive maximum. Use the label IDs in [`LABELS`](./eval_IXI.py).

| Dataset | Contents of `--data-dir` |
| --- | --- |
| [IXI](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/TransMorph_on_IXI.md) | One `.pkl` file containing `(image, labels)` per subject, sorted by filename. Only load pickle files from trusted sources. |
| [OASIS](https://github.com/adalca/medical-datasets/blob/master/neurite-oasis.md) | One directory per subject containing `aligned_norm.nii.gz` and `aligned_seg35.nii.gz`, sorted by directory name. |
| [LPBA40](https://github.com/tzayuan/TransMatch_TMI) | Images in `delineation_l_norm/` and labels in `LPBA40/label/` as `.nii.gz` files. Match by a shared prefix such as `S01_` or by identical filenames. The loader takes the first ten IDs in descending lexicographic order. |

Each subject serves as the fixed image once. The next subject supplies the moving image. The final pair uses the last subject as fixed and the first as moving.

~~~bash
python eval_IXI.py --data IXI --data-dir /path/to/IXI/Test --output-dir output/ixi-test
python eval_IXI.py --data OASIS --data-dir /path/to/OASIS/test --output-dir output/oasis-test
python eval_IXI.py --data LPBA --data-dir /path/to/LPBA40-data --output-dir output/lpba-test
~~~

## Read the results

Each output directory contains the run configuration in `setting.txt` and the results in `result.npz`. Use a separate directory per run to keep earlier results. The example reads the synthetic run. Substitute the relevant output path for your own data.

~~~python
import numpy as np

with np.load("output/synthetic/result.npz") as run:
    # Average the final Dice over labels for each image pair.
    dice = 100 * run["dice"][:, -1, :].mean(axis=1)
    fv = 100 * run["bg_grad"][:, 0]
    for i, moving in enumerate(run["moving"]):
        print(f"{moving} -> {run['fixed'][i]}  Dice {dice[i]:.2f}%  FV {fv[i]:.4f}%")
~~~

**Folding rate (FV).** The script counts negative Jacobian determinants on the final full-resolution deformation and divides by the total voxel count. With sparse sampling, it sets determinants outside the evaluation ROI to one. In both modes, the outer faces without a forward neighbor also receive one. Keep the evaluation mask consistent when comparing FV across runs. To isolate the effect of DC, change only `--weight-dis`.

| Array | Contents |
| --- | --- |
| `moving`, `fixed`, `time` | Subject names and elapsed seconds per pair |
| `dice`, `labels` | Dice by pair, logged iteration and label, plus label IDs in column order. A label missing from both volumes scores zero. |
| `bg_grad` | Folded fraction, mean absolute determinant and standard deviation of absolute determinants per pair |
| `loss` | Intensity, Jacobian and smoothness losses, folded fraction and DC loss at each log entry. Loss terms are measured before each logged update. Final Dice and FV use the updated model. |
| `jacobian_files` | Relative paths to determinant maps in `jacobian/` when `--save-jacobian-maps` is enabled |

## Citation

If you use DisIR, please cite our [ACCV 2026 paper](https://openaccess.thecvf.com/content/ACCV2026/html/Wang_Distance_Consistency_Regularization_towards_Diffeomorphic_Image_Registration_ACCV_2026_paper.html). [Download the BibTeX entry](./DisIR.bib).

~~~bibtex
@InProceedings{Wang_2026_ACCV,
    author    = {Wang, Zhicheng and Song, Hongkang and Xu, Liang and Jin, Xin and Zeng, Wenjun and Xu, Chen and Xin, Yu and Yang, Bo},
    title     = {Distance Consistency Regularization towards Diffeomorphic Image Registration},
    booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
    month     = {December},
    year      = {2026},
    pages     = {4871-4888}
}
~~~

## License

The DisIR code is licensed under [CC BY-NC-SA 4.0](./LICENSE). The [IXI demo data](./IXI_demo/README.md) are distributed separately under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
