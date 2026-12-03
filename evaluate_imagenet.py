"""
Evaluation for the Guided Diffusion / ImageNet-1k experiment -- matches
SimA's ACTUAL INv2_attack.py (confirmed from their real source): class-
conditional checkpoint, stratified n-per-class sampling, Resize(BICUBIC)+
CenterCrop preprocessing, labels passed to every query.

Usage:
    python evaluate_imagenet.py \
        --checkpoint models/256x256_diffusion.pt \
        --imagenet1k_root ./data/imagenet1k \
        --imagenetv2_root ./data/imagenetv2_extracted
"""
import argparse
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, ".")

from guided_diffusion_adapter import load_guided_diffusion
from imagenet_data import load_imagenet_member_heldout


from attacks.loss_attack import loss_statistic
from attacks.pia import pia_statistic
from attacks.sima import sima_statistic, sima_mc_statistic
from attacks.secmi import secmi_statistic


def tpr_at_fpr(labels, scores, target_fpr=0.01):
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = fpr <= target_fpr
    if not np.any(mask):
        return 0.0
    return float(tpr[mask].max())


def best_balanced_accuracy(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    acc = (tpr * n_pos + (1 - fpr) * n_neg) / len(labels)
    return float(acc.max())


def summarize(labels, raw_stat, higher_raw_means_member):
    scores = raw_stat if higher_raw_means_member else -raw_stat
    return {
        "auc": roc_auc_score(labels, scores),
        "asr": best_balanced_accuracy(labels, scores),
        "tpr@1%fpr": tpr_at_fpr(labels, scores, 0.01),
    }


def compute_stat_batched_labeled(fn, images, labels, model_wrapper, batch_size, device):
    """For q=1 methods only -- no internal repeat_interleave, 1:1 image:label."""
    out = []
    for start in range(0, images.shape[0], batch_size):
        end = start + batch_size
        img_batch = images[start:end].to(device)
        label_batch = labels[start:end].to(device)
        model_wrapper.current_labels = label_batch
        out.append(fn(x0=img_batch).cpu())
    model_wrapper.current_labels = None
    return torch.cat(out)


def compute_stat_batched_labeled_mc(fn, images, labels, model_wrapper, batch_size, device, q):
    """For SimA-MC specifically -- sima_mc_statistic loops internally over q
    draws, calling query_eps with the ORIGINAL (unexpanded) batch size on
    EACH iteration, not one single repeat_interleave-expanded call. So
    current_labels should NOT be repeated here -- unlike LRT+Shape-MC's own
    compute_norms_per_radius_labeled, which genuinely does one expanded call
    and needs repeated labels to match. These are two different internal
    batching strategies; q is accepted for API consistency but unused."""
    out = []
    for start in range(0, images.shape[0], batch_size):
        end = start + batch_size
        img_batch = images[start:end].to(device)
        label_batch = labels[start:end].to(device)
        model_wrapper.current_labels = label_batch  # NOT repeated
        out.append(fn(x0=img_batch).cpu())
    model_wrapper.current_labels = None
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    # Either --split_file (the self-split experiment) or both roots (the
    # original ImageNet-1k-member / ImageNetV2-held-out design) must be given.
    ap.add_argument("--imagenet1k_root", type=str, default=None)
    ap.add_argument("--imagenetv2_root", type=str, default=None)
    ap.add_argument("--n_per_class", type=int, default=3)
    ap.add_argument("--split_file", type=str, default=None,
                     help="prebuilt self-split (.pt) from build_v2_selfsplit.py, "
                          "optionally narrowed by subset_split.py. Members and "
                          "non-members are disjoint halves of ImageNetV2, so "
                          "they are identically distributed by construction. "
                          "Overrides --imagenet1k_root/--imagenetv2_root.")
    ap.add_argument("--max_per_side", type=int, default=None,
                     help="subsample the split to this many images per side. "
                          "Cost is roughly linear in it: at 5000/side and "
                          "batch_size 8, Loss alone takes hours.")
    ap.add_argument("--methods", type=str, default=None,
                     help="comma-separated subset to run: loss,pia,sima,"
                          "sima_mc,secmi. Default runs all five. Loss, PIA and "
                          "SimA together are well under an hour at 250 "
                          "images/side; SecMI and SimA-MC(30) are much slower.")
    ap.add_argument("--t_grid", type=int, nargs="+", default=list(range(0, 200, 10)))
    ap.add_argument("--secmi_k", type=int, default=15,
                     help="moderate compromise: standard default is 10 (expensive at this "
                          "scale), earlier cost-cut used 20 (likely too coarse, near-chance "
                          "result). 15 splits the difference.")
    ap.add_argument("--secmi_t_grid", type=int, nargs="+",
                     default=[20, 50, 80, 110, 140, 170, 190],
                     help="moderately larger than the earlier 4-value cost-cut grid, "
                          "short of the full 10-value dense grid")
    ap.add_argument("--sima_mc_t_grid", type=int, nargs="+", default=[10, 50, 90, 130, 190],
                     help="dedicated, smaller grid for SimA-MC (was inheriting the full "
                          "20-value --t_grid, making mc=30 cost ~31h alone). Matches "
                          "Shape's 5-value grid size for a fairer cost comparison.")
    ap.add_argument("--sima_mc_grid", type=int, nargs="+", default=[10, 30],
                     help="matches SimA's own Table 3 rows (#mc=10, #mc=30)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    print("Loading CLASS-CONDITIONAL guided-diffusion checkpoint...")
    diffusion = load_guided_diffusion(args.checkpoint, device=device, T=args.T)
    model_wrapper = diffusion.model
    print("Loaded.")

    if args.split_file:
        blob = torch.load(args.split_file)
        member_images, member_labels = blob["member_images"], blob["member_labels"]
        heldout_images, heldout_labels = blob["nonmember_images"], blob["nonmember_labels"]
        dataset_desc = f"self-split {args.split_file}"
        print(f"Loaded prebuilt split: {args.split_file}")
        print(f"  {len(member_images)} members / {len(heldout_images)} non-members")
        if args.max_per_side and args.max_per_side < len(member_images):
            keep_m = rng.permutation(len(member_images))[: args.max_per_side]
            keep_h = rng.permutation(len(heldout_images))[: args.max_per_side]
            member_images, member_labels = member_images[keep_m], member_labels[keep_m]
            heldout_images, heldout_labels = heldout_images[keep_h], heldout_labels[keep_h]
            print(f"  subsampled to {len(member_images)} per side (--max_per_side)")
    else:
        if not (args.imagenet1k_root and args.imagenetv2_root):
            ap.error("give --split_file, or both --imagenet1k_root and "
                     "--imagenetv2_root")
        member_images, member_labels, heldout_images, heldout_labels = \
            load_imagenet_member_heldout(
                args.imagenet1k_root, args.imagenetv2_root,
                n_per_class=args.n_per_class, seed=args.seed)
        dataset_desc = "ImageNet-1k (member) / ImageNetV2 (held-out)"

    def split_val_test(n):
        perm = rng.permutation(n)
        half = n // 2
        return perm[:half], perm[half:]

    m_calib_idx, m_eval_idx = split_val_test(len(member_images))
    h_calib_idx, h_eval_idx = split_val_test(len(heldout_images))
    member_calib, member_calib_labels = member_images[m_calib_idx], member_labels[m_calib_idx]
    member_eval, member_eval_labels = member_images[m_eval_idx], member_labels[m_eval_idx]
    heldout_calib, heldout_calib_labels = heldout_images[h_calib_idx], heldout_labels[h_calib_idx]
    heldout_eval, heldout_eval_labels = heldout_images[h_eval_idx], heldout_labels[h_eval_idx]
    print(f"Validation: {len(member_calib)} member / {len(heldout_calib)} held-out")
    print(f"Test:       {len(member_eval)} member / {len(heldout_eval)} held-out")

    labels_calib = np.concatenate([np.ones(len(member_calib)), np.zeros(len(heldout_calib))])
    labels_eval = np.concatenate([np.ones(len(member_eval)), np.zeros(len(heldout_eval))])

    results = {}

    _ALL_METHODS = ("loss", "pia", "sima", "sima_mc", "secmi")
    if args.methods:
        selected = tuple(m.strip() for m in args.methods.split(",") if m.strip())
        unknown = [m for m in selected if m not in _ALL_METHODS]
        if unknown:
            ap.error(f"unknown --methods {unknown}; choose from {list(_ALL_METHODS)}")
    else:
        selected = _ALL_METHODS

    def run(name):
        if name in selected:
            return True
        print(f"\n[skipping {name} (--methods)]")
        return False

    def calibrate_and_eval(method_label, stat_fn, higher_raw_means_member, t_candidates,
                            batched_fn=compute_stat_batched_labeled, q=1):
        best_t, best_auc = None, -1
        for t in t_candidates:
            s_m = batched_fn(lambda x0, t=t: stat_fn(x0, t), member_calib,
                              member_calib_labels, model_wrapper, args.batch_size, device,
                              *([q] if batched_fn is compute_stat_batched_labeled_mc else []))
            s_h = batched_fn(lambda x0, t=t: stat_fn(x0, t), heldout_calib,
                              heldout_calib_labels, model_wrapper, args.batch_size, device,
                              *([q] if batched_fn is compute_stat_batched_labeled_mc else []))
            raw = torch.cat([s_m, s_h]).numpy()
            scores = raw if higher_raw_means_member else -raw
            auc = roc_auc_score(labels_calib, scores)
            if auc > best_auc:
                best_auc, best_t = auc, t
        print(f"  [{method_label}] calibrated t={best_t} (val AUC={best_auc:.4f})")

        s_m = batched_fn(lambda x0: stat_fn(x0, best_t), member_eval,
                          member_eval_labels, model_wrapper, args.batch_size, device,
                          *([q] if batched_fn is compute_stat_batched_labeled_mc else []))
        s_h = batched_fn(lambda x0: stat_fn(x0, best_t), heldout_eval,
                          heldout_eval_labels, model_wrapper, args.batch_size, device,
                          *([q] if batched_fn is compute_stat_batched_labeled_mc else []))
        raw = torch.cat([s_m, s_h]).numpy()
        metrics = summarize(labels_eval, raw, higher_raw_means_member)
        results[method_label] = (metrics, {"t": best_t})
        print(f"  [{method_label}] TEST: AUC={metrics['auc']:.4f} ASR={metrics['asr']:.4f} "
              f"TPR@1%FPR={metrics['tpr@1%fpr']:.4f}")

    if run("loss"):
        print("\n=== Loss ===")
        t0 = time.time()
        calibrate_and_eval("Loss", lambda x0, t: loss_statistic(diffusion, x0, t, device),
                            higher_raw_means_member=False, t_candidates=args.t_grid)
        print(f"  ({time.time()-t0:.1f}s)")

    if run("pia"):
        print("\n=== PIA ===")
        t0 = time.time()
        calibrate_and_eval("PIA", lambda x0, t: pia_statistic(diffusion, x0, t, device),
                            higher_raw_means_member=False, t_candidates=args.t_grid)
        print(f"  ({time.time()-t0:.1f}s)")

    if run("sima"):
        print("\n=== SimA (l4) ===")
        t0 = time.time()
        calibrate_and_eval("SimA (l4)", lambda x0, t: sima_statistic(diffusion, x0, t, device, p=4),
                            higher_raw_means_member=False, t_candidates=args.t_grid)
        print(f"  ({time.time()-t0:.1f}s)")

    if run("sima_mc"):
        for mc in args.sima_mc_grid:
            print(f"\n=== SimA-MC (l4, mc={mc}) ===")
            t0 = time.time()
            calibrate_and_eval(
                f"SimA-MC (l4, mc={mc})",
                lambda x0, t, mc=mc: sima_mc_statistic(diffusion, x0, t, device, n_mc=mc, p=4),
                higher_raw_means_member=False, t_candidates=args.sima_mc_t_grid,
                batched_fn=compute_stat_batched_labeled_mc, q=mc)
            print(f"  ({time.time()-t0:.1f}s)")

    if run("secmi"):
        print("\n=== SecMI_stat ===")
        t0 = time.time()
        secmi_candidates = [t for t in args.secmi_t_grid if t > args.secmi_k]
        calibrate_and_eval(
            "SecMI_stat",
            lambda x0, t: secmi_statistic(diffusion, x0, t_sec=t, k=args.secmi_k, device=device),
            higher_raw_means_member=False, t_candidates=secmi_candidates)
        print(f"  ({time.time()-t0:.1f}s)")


    print("\n" + "=" * 70)
    print(f"Dataset: {dataset_desc}, "
          "Guided Diffusion 256x256 CLASS-CONDITIONAL")
    print(f"{'Method':<28} {'ASR':>8} {'AUC':>8} {'TPR@1%FPR':>10} {'chosen hp'}")
    print("-" * 70)
    for label, (m, hp) in results.items():
        print(f"{label:<28} {m['asr']*100:>7.2f}% {m['auc']*100:>7.2f}% "
              f"{m['tpr@1%fpr']*100:>9.2f}%  {hp}")
    print("=" * 70)
    print("NOTE: every method in this table is a BASELINE. DIME itself is")
    print("produced by evaluate_dime_imagenet.py (ImageNet-1k vs ImageNetV2)")
    print("or evaluate_dime_imagenet_control.py (self-split).")
    print("=" * 70)


if __name__ == "__main__":
    main()
