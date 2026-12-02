# Are Well-Trained Surrogates Optimal?
## Rethinking the Surrogate Role with Instability for Unlearnable Examples

Official implementation of **“Are Well-Trained Surrogates Optimal? Rethinking the Surrogate Role with Instability for Unlearnable Examples”** (NeurIPS 2026).

**Authors:** Binze Wang, Jinyu Tian (corresponding author), Xingrun Wang, and Jianqing Li.

---

## Overview

Unlearnable Examples (UEs) protect data against unauthorized model training by adding imperceptible perturbations that reduce the generalization performance of models trained on the protected data.

Most existing surrogate-based UE methods generate perturbations using a well-trained surrogate model. This practice implicitly assumes that a better-trained surrogate produces more effective unlearnable perturbations. **This paper challenges that assumption.**

We show that poisoning effectiveness depends strongly on the surrogate's training stage and its sensitivity to input perturbations. In particular, surrogate stability follows a non-monotonic pattern during standard training:

**Stable → Unstable → Stable**

Perturbations generated from an intermediate, highly unstable surrogate can be substantially more effective than those generated from the final, well-trained checkpoint.

We develop a stability-based selection strategy for both single-level and bi-level UE methods, without changing the underlying perturbation-generation algorithms.

## Key Contributions

1. **Rethinking surrogate selection.** We identify the suboptimality of the conventional well-trained-surrogate choice and reveal the relationship between surrogate instability and poisoning effectiveness.
2. **Stability-guided selection.** We introduce stability metrics for selecting checkpoints in single-level methods and perturbation-generation runs in bi-level methods.
3. **Extensive evaluation.** Experiments cover five datasets and multiple representative UE methods and model architectures. The proposed selection strategy consistently improves poisoning effectiveness over the conventional well-trained-surrogate choice.

## Method

### 1. Stability metric for single-level UEs

For a surrogate model $h$, we define its stability score as

$$
\mathcal{I}(h)=
\mathbb{E}_{\mathbf{x}\sim\mathcal{D}_C}
\left[
\|\boldsymbol{\eta}\|_2
\|\nabla_{\mathbf{x}}\ell(h,\mathbf{x})\|_2
+
\frac{1}{2}\|\boldsymbol{\eta}\|_2^2
\rho\!\left(H_{\mathbf{x}}\ell(h,\mathbf{x})\right)
\right],
$$

where $\mathcal{D}_C$ is the clean training distribution, $\boldsymbol{\eta}$ is the perturbation, and $\rho(\cdot)$ denotes the spectral radius of the input Hessian.

Given a surrogate training trajectory $\{h_S^t\}_{t=1}^{T}$, we select the checkpoint with the largest stability score:

$$
t^*=\arg\max_{t\in[1,T]}\mathcal{I}(h_S^t).
$$

For ensemble-based methods, we select a consecutive window of checkpoints with the largest average stability score.

### 2. Stability-based selection for bi-level UEs

In bi-level optimization, the surrogate evolves jointly with the perturbations. We evaluate the average stability over the optimization trajectory:

$$
\bar{\mathcal{I}}(h)
=
\frac{1}{m}\sum_{t=1}^{m}\mathcal{I}(h_S^t).
$$

A larger average stability score is used to identify more promising perturbation-generation runs.

### 3. Overall workflow

```mermaid
flowchart LR
    A[Train surrogate model] --> B[Measure surrogate stability]
    B --> C[Select unstable checkpoint or run]
    C --> D[Generate unlearnable perturbations]
    D --> E[Train target model on protected data]
    E --> F[Evaluate on clean test data]
```

## Experimental Highlights

Lower target-model test accuracy indicates stronger poisoning effectiveness.

| Setting | Conventional selection | Stability-guided selection |
|---|---:|---:|
| TAP, CIFAR-10, $\epsilon=1/255$ | 46.02% | **22.98%** |
| EM, CIFAR-10, $\epsilon=1/255$ | 94.20% | **10.67%** |
| SEP, CIFAR-100, $\epsilon=4/255$ | 40.33% | **1.03%** |

The paper also reports an average reduction of approximately **18%** in target-model test accuracy compared with using well-trained surrogates.

## Repository Structure

| File / Directory | Description |
|---|---|
| `main.py` | Trains CIFAR-10 surrogate models and saves epoch checkpoints. |
| `surrogate_model_analysis.py` | Estimates input-gradient norms and input-Hessian spectral radii along a surrogate training trajectory. |
| `perturbation.py` | Generates class-wise or sample-wise perturbations using the configured min-min, min-max, random, or target-poison objective. |
| `poisoning.py` | Trains target models on clean or poisoned datasets. |
| `dataset.py` | Dataset loaders and poisoned-dataset wrappers. |
| `toolbox.py` | Perturbation optimization utilities. |
| `trainer.py`, `evaluator.py` | Model training and evaluation utilities. |
| `models/` | Model architectures. |
| `fast_autoaugment/` | Fast AutoAugment implementation used by the data pipeline. |

## Getting Started

### Requirements

Use a PyTorch and torchvision installation compatible with your Python and CUDA environment. The current scripts also import the following packages:

```bash
pip install numpy matplotlib pandas scikit-learn tqdm pillow mlconfig pyhessian
```

The repository does not currently include a pinned `requirements.txt`; package versions may need to be adapted to your environment.

### 1. Train a CIFAR-10 surrogate

`main.py` downloads CIFAR-10 through torchvision (under `~/data` by default), trains the selected model for 60 epochs, and saves checkpoints to:

```text
experiment/<ModelName>/checkpoint/ckpt-<epoch>.pth
```

For example:

```bash
python main.py --model_type ResNet18
```

Supported model names in `main.py` are `ResNet18`, `GoogLeNet`, `VGG19`, `DenseNet121`, and `MobileNetV2`.

### 2. Analyze surrogate stability

Before running `surrogate_model_analysis.py`, make the following environment-specific adjustments in the script:

- Change the CIFAR-10 root from the placeholder `/slurm/home/xxx/data` to your dataset directory.
- Set the checkpoint loop range to the number of checkpoints available. The current script loops over 200 epochs, whereas `main.py` trains for 60 epochs by default.
- Ensure that `experiment/surrogate_model_analysis/` exists before saving the output.

Then run:

```bash
python surrogate_model_analysis.py --model_type ResNet18
```

The script estimates the input-gradient norm and the largest absolute eigenvalue of the input Hessian using a Lanczos procedure. It saves the resulting trajectories as `.npy` files and a plot under `experiment/surrogate_model_analysis/`.

### 3. Generate perturbations

`perturbation.py` supports class-wise and sample-wise perturbations. The `--epsilon` and `--step_size` arguments are specified in pixel-value units (0–255) and are divided by 255 internally. For example, `--epsilon 1` corresponds to an $\ell_\infty$ budget of $1/255$.

The following is an example command for generating class-wise target-poison (TAP-style) perturbations from a selected surrogate checkpoint:

```bash
python perturbation.py \
  --version resnet18 \
  --config_path configs/cifar10 \
  --load_model \
  --load_model_epoch 32 \
  --attack_type target-poison \
  --perturb_type classwise \
  --epsilon 1 \
  --exp_name runs/tap_cifar10_eps1
```

The generated perturbation tensor is saved as `perturbation.pt` under the experiment directory.

**Important:** this command requires a configuration file at `configs/cifar10/resnet18.yaml`. The current public repository snapshot does not contain the `configs/` directory. In addition, the checkpoint-loading branch in `perturbation.py` currently uses a hard-coded path (`../V59/checkpoint/ckpt-<epoch>.pth` for the listed model versions). Update that path to the checkpoint you want to use before running the command.

### 4. Train a target model on poisoned data

`poisoning.py` provides the target-model training entry point. A representative command is:

```bash
python poisoning.py \
  --version resnet18 \
  --config_path configs/cifar10 \
  --train \
  --train_data_type PoisonCIFAR10 \
  --test_data_type CIFAR10 \
  --perturb_type classwise \
  --perturb_tensor_filepath /path/to/perturbation.pt \
  --poison_rate 1.0 \
  --train_data_path /path/to/cifar10 \
  --test_data_path /path/to/cifar10 \
  --exp_name runs/target_cifar10
```

This entry point also requires the corresponding `configs/cifar10/resnet18.yaml` configuration. Dataset paths and configuration fields should be set for your environment.

## Reproducibility Notes

The repository contains the core training, stability-analysis, perturbation-generation, and target-training scripts. The current public snapshot does **not** include all experiment configuration YAML files, pretrained checkpoints, or dataset files. Therefore, the commands above document the code entry points and required arguments; the environment-specific configuration and checkpoint paths must be supplied before running the full pipeline.

For exact reproduction of a particular table or experiment, use the dataset, surrogate checkpoint, perturbation budget, target architecture, and optimization settings specified in the paper.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wang2026welltrainedsurrogates,
  title     = {Are Well-Trained Surrogates Optimal? Rethinking the Surrogate Role with Instability for Unlearnable Examples},
  author    = {Wang, Binze and Tian, Jinyu and Wang, Xingrun and Li, Jianqing},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
