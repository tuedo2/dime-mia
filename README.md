# DIME: Denoiser Ideal Membership Error

Code to reproduce the results in our DIME paper. Given a diffusion
model checkpoint, this repo evaluates membership inference attacks
(including DIME, our method) against it, matching the tables and figures
in the paper.

## 0. Artifact availability

- **License:** MIT (see `LICENSE`). Baseline attacks and model code adapted
  from prior work remain under their original licenses; `LICENSE` lists each
  component and the paper to cite for it.
- **Archival version:** this repository is archived on Zenodo under the
  concept DOI `https://doi.org/10.5281/zenodo.24808457`, which always
  resolves to the latest archived release. Each release also carries its
  own immutable version DOI, listed on the Zenodo record; the version
  evaluated for the paper is v1.0.3,
  `https://doi.org/10.5281/zenodo.24808892`. The GitHub repository is the
  development version.
- **How to cite:** see `CITATION.cff`.
- **What is *not* included:** no model checkpoints, datasets, or other
  third-party files are redistributed here. Sections 2 and 3 give the
  provenance of each and the exact commands to obtain or regenerate it.
  Everything in this repository is source code and documentation, so a
  fresh clone is a few hundred kilobytes.

### What's in this repository

| Path | Purpose |
|---|---|
| `dime_core.py` | The DIME statistic: base/perturbed queries, the level and divergence estimators, and the calibration grid search. |
| `evaluate_dime.py` | DIME on a DDPM checkpoint (CIFAR-10/100, STL10-U, CelebA). |
| `evaluate_dime_imagenet.py` | DIME on the class-conditional Guided Diffusion ImageNet checkpoint. |
| `evaluate.py` | Baselines (Loss, PIA, SecMI, SimA, SimA-MC) on a DDPM checkpoint. |
| `evaluate_imagenet.py` | The same baselines on the ImageNet checkpoint, for either the ImageNet-1k/V2 design or a self-split (`--split_file`). |
| `evaluate_dime_ablation.py` | Section 9: the bias-only / crowd-only / combined / M arms and the shuffle placebos, all from one shared query cache. |
| `evaluate_dime_imagenet_control.py` | Section 8: DIME on an ImageNetV2 self-split, with the stock checkpoint as a negative control. |
| `build_v2_selfsplit.py` | Section 8: splits ImageNetV2 into two disjoint, class-matched halves. |
| `subset_split.py` | Section 8: deterministically narrows a split so fine-tuning and evaluation see identical members. |
| `finetune_adm_v2.py` | Section 8: MPI-free fine-tuning of the Guided Diffusion checkpoint on one half of the split. |
| `probe_memorization_t.py` | Section 8: one-query-per-image diagnostic for whether a checkpoint memorised its members, and at which timestep. |
| `run_imagenet_selfsplit.sh` | Section 8: driver for the whole self-split pipeline. |
| `attacks/` | One module per baseline attack. |
| `ddpm/` | DDPM model and diffusion process for the from-scratch checkpoints. |
| `train.py`, `train_dpsgd.py` | Non-private and DP-SGD training (STL10-U, CelebA). |
| `make_split.py` | Member / held-out splits for the main results table. |
| `make_split_celeba_identity_aware_capped.py` | The identity-aware capped CelebA split, used **only** by the DP-SGD section. |
| `data.py`, `imagenet_data.py`, `checkpoint_loader.py`, `guided_diffusion_adapter.py` | Dataset, checkpoint and model-wrapper plumbing. |
| `docs/` | Figure sources for the project page. |

## 1. Setup

Two isolated environments are required: one for everything except DP-SGD
training, and a second used only for DP-SGD training (kept separate to
avoid a dual-cuDNN conflict introduced by `opacus`).

```bash
python -m venv venv-mia
source venv-mia/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121

python -m venv venv-mia-dpsgd
source venv-mia-dpsgd/bin/activate
pip install -r requirements_dpsgd.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

## 2. Getting model checkpoints

| Dataset | Source | How to obtain |
|---|---|---|
| CIFAR-10, CIFAR-100 | SecMI (Duan et al., ICML 2023) | Clone [jinhaoduan/SecMI](https://github.com/jinhaoduan/SecMI) and follow their README's checkpoint download link. Place the resulting files as `checkpoints/secmi_cifar10.pt`, `checkpoints/secmi_cifar100.pt`. |
| ImageNet-1k (Guided Diffusion) | OpenAI, class-conditional | Download `256x256_diffusion.pt` from the links in [openai/guided-diffusion](https://github.com/openai/guided-diffusion)'s README. Place at `models/256x256_diffusion.pt`. |
| STL10-U | Trained by us | No public checkpoint -- train from scratch, see Section 4 below. |
| CelebA (vanilla + DP-SGD) | Trained by us | No public checkpoint -- train from scratch, see Section 4 below. |

## 3. Data

Standard datasets (CIFAR-10, CIFAR-100, STL10, CelebA) are downloaded
automatically by `torchvision` on first use via `data.py`; point
`--data_root` at wherever you want them cached.

**ImageNet-1k and ImageNetV2** are not auto-downloaded. Obtain ImageNet-1k
through the standard ILSVRC access process, and ImageNetV2 from
[modestyachts/ImageNetV2](https://github.com/modestyachts/ImageNetV2).
Point `--imagenet1k_root` / `--imagenetv2_root` at their locations.

**CelebA (main table) and STL10-U both use a plain, naive random
member/held-out split**, generated by `make_split.py`:

```bash
python make_split.py --dataset stl10u --out_path ./data/stl10u_split.npz
python make_split.py --dataset celeba --out_path ./data/celeba_split.npz
```

By default this draws **10,000 members for STL10-U and 30,000 for CelebA**
(10k/10k and 30k/30k member/held-out), rather than half of each dataset's
total size. This matters for CelebA in particular: its official training
split is 162,770 images, so relying on an automatic `n_total // 2` default
would silently produce a far larger member set than the one used in the
paper. Override with `--n_member` if you need a different size.

These are our own splits and are **not** the splits used by SimA; do not
expect them to line up with the split sizes quoted in that paper.

For CIFAR-10/CIFAR-100, use the member split files provided directly by
SecMI's repo (`member_split.npz`, `cifar100_split.npz`) rather than
regenerating your own.

**The identity-aware, capped CelebA split is used only for the DP-SGD
defense section (Section 7)** -- see the command there. Do not use it for
the main results table, and do not use the naive split above for the
DP-SGD section; they answer different questions and are not
interchangeable.

## 4. Training checkpoints from scratch

### Main results table (STL10-U, CelebA)

```bash
source venv-mia/bin/activate

python train.py --data_root ./data --dataset stl10u \
    --split_path ./data/stl10u_split.npz \
    --logdir ./logs/stl10u_ddpm --batch_size 128 \
    --lr 2e-4 --warmup 5000 --grad_clip 1.0 --ema_decay 0.999 \
    --total_steps 18000 --ckpt_every 2000 --sample_every 2000

python train.py --data_root ./data --dataset celeba \
    --split_path ./data/celeba_split.npz \
    --logdir ./logs/celeba_ddpm --batch_size 128 \
    --lr 2e-4 --warmup 5000 --grad_clip 1.0 --ema_decay 0.999 \
    --total_steps 60000 --ckpt_every 10000 --sample_every 10000
```

These are the step counts used for the paper: 18k for STL10-U and 60k for
CelebA, both from scratch on a single A40. Training writes checkpoints to
`<logdir>/ckpts/`; the evaluation commands below read
`<logdir>/ckpts/latest.pt`.

### DP-SGD defense section (Section 7 only)

These checkpoints use a *different* CelebA split (identity-aware, capped
-- see Section 7) and are not part of the main results table.

```bash
source venv-mia/bin/activate

python train.py --data_root ./data --dataset celeba \
    --split_path ./data/celeba_split_n1000_identity_aware_capped.npz \
    --logdir ./logs/celeba_ddpm_nondp_n1000 --batch_size 32 \
    --lr 2e-4 --warmup 5000 --grad_clip 1.0 --ema_decay 0.999 \
    --total_steps 15625 --ckpt_every 4000 --sample_every 4000
```

For DP-SGD checkpoints, switch environments (opacus is isolated):

```bash
source venv-mia-dpsgd/bin/activate

python train_dpsgd.py --data_root ./data --dataset celeba \
    --split_path ./data/celeba_split_n1000_identity_aware_capped.npz \
    --logdir ./logs/celeba_ddpm_dpsgd_eps1_n1000 \
    --target_epsilon 1.0 --epochs 500 --batch_size 32 --max_physical_batch_size 32 \
    --ckpt_every_epochs 100
# repeat with --target_epsilon 4.0 and 10.0 for the other privacy budgets
```

## 5. Running DIME

**Always pass `--n_calib` and `--n_eval` explicitly, and pass the same
values to `evaluate_dime.py` and to `evaluate.py`.** Their defaults differ
(`--n_eval` is 5000 in the first and 12500 in the second), so omitting the
flag scores DIME and the baselines on different evaluation sets -- and
because the RNG draw order shifts with the size, on different images, not
merely a different number of them. The values below are the ones used for
the paper.

```bash
source venv-mia/bin/activate

# CIFAR-10   (member split 25k/25k, from SecMI)
python evaluate_dime.py \
    --checkpoint checkpoints/secmi_cifar10.pt --dataset cifar10 \
    --data_root ./data --split_path ./data/member_split.npz \
    --n_calib 500 --n_eval 12500 \
    --q_ref_grid 1 10 30 --batch_size 128

# CIFAR-100  (member split 25k/25k, from SecMI)
python evaluate_dime.py \
    --checkpoint checkpoints/secmi_cifar100.pt --dataset cifar100 \
    --data_root ./data --split_path ./data/cifar100_split.npz \
    --n_calib 500 --n_eval 12500 \
    --q_ref_grid 1 10 30 --batch_size 128

# STL10-U    (member split 10k/10k, ours; see Section 3)
python evaluate_dime.py \
    --checkpoint logs/stl10u_ddpm/ckpts/latest.pt --dataset stl10u \
    --data_root ./data --split_path ./data/stl10u_split.npz \
    --n_calib 500 --n_eval 5000 \
    --q_ref_grid 1 10 30 --batch_size 128

# CelebA     (member split 30k/30k, ours; see Section 3)
python evaluate_dime.py \
    --checkpoint logs/celeba_ddpm/ckpts/latest.pt --dataset celeba \
    --data_root ./data --split_path ./data/celeba_split.npz \
    --n_calib 500 --n_eval 10000 \
    --q_ref_grid 1 10 30 --batch_size 128
```

For ImageNet-1k / Guided Diffusion (class-conditional):

```bash
python evaluate_dime_imagenet.py \
    --checkpoint models/256x256_diffusion.pt \
    --imagenet1k_root /path/to/imagenet1k \
    --imagenetv2_root /path/to/imagenetv2 \
    --n_per_class 3 --q_ref_grid 1 10 30 --batch_size 24
```

This prints Level, Combined, and M results per `q_ref` tier; **Combined is
the method reported as DIME in the paper.**

## 6. Running baselines (Loss, PIA, SecMI, SimA, SimA-MC)

Same four datasets, with `--n_calib` / `--n_eval` matched to Section 5 so
that DIME and the baselines are scored on identical evaluation sets:

```bash
python evaluate.py \
    --checkpoint checkpoints/secmi_cifar10.pt --dataset cifar10 \
    --data_root ./data --split_path ./data/member_split.npz \
    --n_calib 500 --n_eval 12500 --batch_size 128

python evaluate.py \
    --checkpoint checkpoints/secmi_cifar100.pt --dataset cifar100 \
    --data_root ./data --split_path ./data/cifar100_split.npz \
    --n_calib 500 --n_eval 12500 --batch_size 128

python evaluate.py \
    --checkpoint logs/stl10u_ddpm/ckpts/latest.pt --dataset stl10u \
    --data_root ./data --split_path ./data/stl10u_split.npz \
    --n_calib 500 --n_eval 5000 --batch_size 128

python evaluate.py \
    --checkpoint logs/celeba_ddpm/ckpts/latest.pt --dataset celeba \
    --data_root ./data --split_path ./data/celeba_split.npz \
    --n_calib 500 --n_eval 10000 --batch_size 128
```

```bash
python evaluate_imagenet.py \
    --checkpoint models/256x256_diffusion.pt \
    --imagenet1k_root /path/to/imagenet1k \
    --imagenetv2_root /path/to/imagenetv2
```

## 7. Reproducing the DP-SGD defense table

Generate the identity-aware, capped split used only in this section (see
Section 3 for why this differs from the main table's split):

```bash
source venv-mia/bin/activate

python make_split_celeba_identity_aware_capped.py \
    --n_member 1000 --max_per_identity 2 \
    --out_path ./data/celeba_split_n1000_identity_aware_capped.npz
```

Then, after training all four checkpoints (Section 4), run
`evaluate_dime.py` and `evaluate.py` against each:

```bash
for CKPT_DIR in celeba_ddpm_nondp_n1000 celeba_ddpm_dpsgd_eps1_n1000 \
                celeba_ddpm_dpsgd_eps4_n1000 celeba_ddpm_dpsgd_eps10_n1000; do
    python evaluate_dime.py \
        --checkpoint logs/${CKPT_DIR}/ckpts/latest.pt \
        --dataset celeba --data_root ./data \
        --split_path ./data/celeba_split_n1000_identity_aware_capped.npz \
        --n_calib 500 --n_eval 500 --q_ref_grid 1 10 30 --batch_size 32
done
```

and the baselines over the same four checkpoints, with matching
`--n_calib` / `--n_eval`:

```bash
for CKPT_DIR in celeba_ddpm_nondp_n1000 celeba_ddpm_dpsgd_eps1_n1000 \
                celeba_ddpm_dpsgd_eps4_n1000 celeba_ddpm_dpsgd_eps10_n1000; do
    python evaluate.py \
        --checkpoint logs/${CKPT_DIR}/ckpts/latest.pt \
        --dataset celeba --data_root ./data \
        --split_path ./data/celeba_split_n1000_identity_aware_capped.npz \
        --n_calib 500 --n_eval 500 --batch_size 32
done
```

## 8. ImageNet self-split experiment

The ImageNet experiment in Section 5 uses ImageNet-1k images as members and
ImageNetV2 images as non-members. Those two sets are not identically
distributed, so an attack can in principle separate them on dataset identity
rather than membership. This section removes that confound by construction.

Members and non-members are **two disjoint halves of ImageNetV2 itself**. The
stock Guided Diffusion checkpoint saw neither half, so attacking it is a
negative control — an above-chance result there would indicate a flaw in the
split, not leakage. We then fine-tune that same checkpoint on side A and
re-run the identical attacks. Same images, same attacks, same search; the
only difference is whether the model was fine-tuned on side A.

Requirements: ImageNetV2 (Section 3), `models/256x256_diffusion.pt`
(Section 2), and a [guided-diffusion](https://github.com/openai/guided-diffusion)
checkout for the model definition used during fine-tuning.

```bash
source venv-mia/bin/activate

V2_ROOT=/path/to/imagenetv2-matched-frequency-format-val \
GD_REPO=/path/to/guided-diffusion \
bash run_imagenet_selfsplit.sh
```

The driver runs four stages (`STAGES=split,stock,ft,attack`, individually
selectable) and its defaults are the configuration that produced the
reported numbers. Equivalently, by hand:

```bash
python build_v2_selfsplit.py --v2_root $V2_ROOT --n_per_class 1 \
    --out data/v2_selfsplit_n1.pt
python subset_split.py --in data/v2_selfsplit_n1.pt --n_per_side 250 \
    --out data/v2_sub250.pt

python finetune_adm_v2.py --split_file data/v2_sub250.pt \
    --checkpoint models/256x256_diffusion.pt --out_dir models/ft250_lr2e-4 \
    --gd_repo $GD_REPO --epochs 400 --batch_size 8 --microbatch 2 \
    --lr 2e-4 --ema_rate 0.99 --save_interval 2000 --log_interval 25

# DIME, and the baselines, on each of the two checkpoints
python evaluate_dime_imagenet_control.py \
    --checkpoint models/ft250_lr2e-4/model_004000.pt \
    --split_file data/v2_sub250.pt --q_ref_grid 30 --seeds 0 \
    --t_grid 300 400 --gamma_grid 0.4 --batch_size 8
python evaluate_imagenet.py \
    --checkpoint models/ft250_lr2e-4/model_004000.pt \
    --split_file data/v2_sub250.pt --methods sima --batch_size 8
```

**One image per class is a deliberately easy regime.** With a
class-conditional model it makes the member image the unique training
example for its conditional. It corresponds to real few-shot fine-tuning,
but the fine-tuned figures are **upper bounds**, not estimates of what a
realistically trained model leaks.

Runtime on one 24 GB GPU: fine-tune ~2.5 h to step 4000 at ~0.45 it/s;
each DIME arm ~50–70 min at two timesteps and one gamma; SimA ~10 min.
`--batch_size 8` is required at 256x256 on 24 GB — the early 256-channel
blocks need roughly 3 GB per activation tensor, so larger batches OOM.

## 9. Ablation: bias vs. crowding, and the placebo controls

DIME's score mixes a level (squared-bias) term and a divergence (local
crowding) term at an angle chosen during calibration. This section measures
what each contributes, and whether the combination is signal or merely the
product of a larger hyperparameter search.

```bash
source venv-mia/bin/activate

python evaluate_dime_ablation.py \
    --checkpoint checkpoints/secmi_cifar100.pt --dataset cifar100 \
    --data_root ./data --split_path ./data/cifar100_split.npz \
    --n_calib 500 --n_eval 5000 --q_ref_grid 30 --batch_size 128
```

All arms are selected and scored from **one shared query cache**, so they
differ only in which statistic they use, never in how many queries they
spend:

| Arm | Statistic |
|---|---|
| `bias_only` | level only (`theta = pi`) — the submitted Level arm |
| `crowd_only` | divergence only, with both signs searched |
| `combined` | free `theta` over `--n_angles` — the method reported as DIME |
| `M` | the theory-fixed weighting, with no `theta` search |

Two placebo controls accompany them. `shuffle_eval` permutes the divergence
statistic across images at evaluation time only. `shuffle_full` permutes it
*and* re-selects every hyperparameter on the permuted signal, keeping the
full search grid — so if the combined arm's advantage came from
hyperparameter flexibility rather than from the crowding signal,
`shuffle_full` would retain it. It does not.

Two cautions when reading the output. The pure arms lie inside the combined
arm's search grid, so the combined arm's *calibration* AUC is greater than
or equal to the bias-only arm's by construction; only the held-out
evaluation numbers are meaningful. And `crowd_only` searches both signs of
the divergence term because the sign of its association with membership
flips with `gamma` — fixing one sign a priori understates it.

## Notes on reproducibility

- Every evaluation script accepts `--seed`; results in the paper use the
  default unless otherwise noted in the corresponding table caption.
- `--t_grid` and `--gamma_grid` defaults differ between the DDPM and
  ImageNet evaluation scripts (ImageNet's calibration region is centered
  at lower $t$) -- see each script's `--help` for the exact defaults used.
- Total DIME query cost per image is `q_ref + 1` (one shared base query,
  plus `q_ref` perturbed queries), reported as `#Query` in all tables.
