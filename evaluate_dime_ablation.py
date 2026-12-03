"""
Controlled ablation of DIME's two signals on REAL checkpoints, written for
the USENIX Security '27 Cycle 1 author response.

What the reviewers asked for
----------------------------
A (core issue 1): "report the perturbed bias estimator alone, the crowding
    estimator alone, their calibrated combination, and SimA-MC using
    identical queries and identical hyperparameter-selection budgets ...
    include variability over perturbation draws and confidence intervals
    for TPR@1%FPR."
C (sole objection): "compare DIME with and without the crowding term on
    real models, using the same perturbations and tuning procedure", and
    show how often a candidate "looks member-like under the bias term but
    then is correctly rejected once crowding is considered."

How this script answers them
----------------------------
Every arm is scored from the SAME cached (hat_L, hat_D) pair per (t, gamma)
cell, so query parity is structural rather than something we arrange: the
level and divergence statistics are computed from one shared set of q+1
queries (see dime_core.compute_level_divergence_batch). The arms differ
only in theta:

    bias_only   theta = pi       -L2_std      (the submitted Level arm)
    crowd_only  theta = 3*pi/2   -D_std
    combined    theta free over --n_angles
    M           theory-fixed weighting, no theta search

Because the pure arms are nested inside the combined search grid, combined
CALIBRATION AUC >= bias-only calibration AUC by construction. Only the
held-out eval numbers are evidence. The script therefore reports the
calibration AUC and the eval AUC for every arm, so the
calibration-to-eval gap can be compared across arms directly -- if the
combined arm's gap is no larger than bias-only's, the extra theta
parameter is not overfitting the calibration split.

Two placebo controls address A's "additional hyperparameter flexibility":

    shuffle_eval  calibrate normally, permute hat_D across eval images.
                  Isolates whether per-image crowding information is what
                  the calibrated combination actually uses.
    shuffle_full  permute hat_D in calibration AND eval, re-selecting
                  (t, gamma, theta) on the permuted signal. The combined
                  arm keeps its entire n_cells * n_angles search budget
                  while crowding carries no information, so anything it
                  still gains over bias-only is attributable to grid size.

The flip table (Reviewer C) is computed at the COMBINED arm's own
(t, gamma) cell, with bias scored at theta = pi on those same cached
arrays, so theta is the only difference between the two decisions.

Scope: the shared ddpm/UNet pipeline (CIFAR-10, CIFAR-100, STL10-U,
CelebA), mirroring evaluate_dime.py. The conditional ImageNet pipeline
needs the aux-label plumbing of evaluate_dime_imagenet.py; keep that
experiment separate, since its member/non-member construction is itself
under review (Reviewer A core issue 2) and mixing the two confounds both.

Usage:
    python evaluate_dime_ablation.py \
        --checkpoint checkpoints/secmi_cifar10.pt --dataset cifar10 \
        --data_root ./data --split_path ./data/member_split.npz \
        --n_calib 1000 --seeds 0 1 2 3 4 \
        --out results/ablation_cifar10.json
"""
import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from dime_core import (
    build_cache, select_arms_from_cache, score_theta_arm, score_M_arm,
    shuffle_cache_D, flip_table, all_metrics, bootstrap_tpr_ci,
    compute_base_query, compute_level_divergence_batch,
    BIAS_ONLY_THETA,
)

from ddpm.model import UNet
from ddpm.diffusion import GaussianDiffusion
from checkpoint_loader import load_checkpoint_flexible
from data import get_member_heldout_loaders, get_train_split_noaug


class LazyEvalCache:
    """
    Computes eval-set (hat_L, hat_D) for a (t, gamma) cell on first request
    and memoizes it. Only the cells some arm actually selects get queried,
    which matters because the full grid over the eval split would cost
    len(t_grid) * len(gamma_grid) * (q+1) forward passes per image.
    """

    def __init__(self, query_fn_factory, x0_eval, sqrt_abar_t_fn, sigma_t_fn,
                 q, device, physical_batch_size):
        self.query_fn_factory = query_fn_factory
        self.x0_eval = x0_eval
        self.sqrt_abar_t_fn = sqrt_abar_t_fn
        self.sigma_t_fn = sigma_t_fn
        self.q = q
        self.device = device
        self.pbs = physical_batch_size
        self._cache = {}
        self.n_cells_queried = 0

    def get(self, t, gamma):
        key = (t, gamma)
        if key not in self._cache:
            query_fn = self.query_fn_factory(t)
            sqrt_abar_t, sigma_t = self.sqrt_abar_t_fn(t), self.sigma_t_fn(t)
            hat_L, hat_D = compute_level_divergence_batch(
                query_fn, self.x0_eval, sqrt_abar_t, sigma_t, gamma, self.q,
                self.device, self.pbs)
            self._cache[key] = (hat_L, hat_D, sqrt_abar_t, sigma_t)
            self.n_cells_queried += 1
        return self._cache[key]


def run_one_seed(seed, args, model_bundle, data_bundle, q_ref):
    """Returns a dict of per-arm results for one perturbation seed."""
    torch.manual_seed(seed)  # seeds the Rademacher z_k draws, not just sampling
    query_fn_factory, sqrt_abar_t_fn, sigma_t_fn, device = model_bundle
    x0_calib, labels_calib, x0_eval, labels_eval = data_bundle

    # ---- calibration: one cache, every arm selected from it ----
    t0 = time.time()
    calib_cache = build_cache(
        query_fn_factory, x0_calib, sqrt_abar_t_fn, sigma_t_fn,
        args.t_grid, args.gamma_grid, q_ref, device, args.batch_size)
    arms = select_arms_from_cache(calib_cache, labels_calib, args.n_angles)
    calib_secs = time.time() - t0

    eval_cache = LazyEvalCache(query_fn_factory, x0_eval, sqrt_abar_t_fn,
                               sigma_t_fn, q_ref, device, args.batch_size)
    out = {"seed": seed, "q_ref": q_ref, "total_query": q_ref + 1, "arms": {}}

    # ---- the four real arms ----
    for name in ("bias_only", "crowd_only", "combined", "M"):
        a = arms[name]
        hat_L_e, hat_D_e, _, sigma_t_e = eval_cache.get(a["t"], a["gamma"])
        if name == "M":
            scores = score_M_arm(hat_L_e, hat_D_e, sigma_t_e,
                                 a["mean"], a["std"], a["sign"])
        else:
            scores = score_theta_arm(hat_L_e, hat_D_e, a["theta"], a["stats"])
        auc, asr, tpr = all_metrics(labels_eval, scores)
        lo, hi = bootstrap_tpr_ci(labels_eval, scores,
                                  n_boot=args.n_boot, seed=seed)
        out["arms"][name] = {
            "t": int(a["t"]), "gamma": float(a["gamma"]),
            "theta": float(a.get("theta", float("nan"))),
            "n_configs": int(a["n_configs"]),
            "calib_auc": float(a["auc"]),
            "eval_auc": auc, "eval_asr": asr, "eval_tpr": tpr,
            "tpr_ci": [lo, hi],
            "calib_eval_gap": float(a["auc"]) - auc,
        }
    out["crowd_only_opposite_sign_calib_auc"] = \
        arms["crowd_only"]["auc_opposite_sign_diagnostic"]

    # ---- matched-cell comparison + flip table (Reviewer C) ----
    # Both arms at the COMBINED arm's cell, so theta is the only difference.
    c = arms["combined"]
    hat_L_c, hat_D_c, _, _ = eval_cache.get(c["t"], c["gamma"])
    comb_scores = score_theta_arm(hat_L_c, hat_D_c, c["theta"], c["stats"])
    bias_matched = score_theta_arm(hat_L_c, hat_D_c, BIAS_ONLY_THETA, c["stats"])
    b_auc, b_asr, b_tpr = all_metrics(labels_eval, bias_matched)
    out["bias_only_at_combined_cell"] = {
        "eval_auc": b_auc, "eval_asr": b_asr, "eval_tpr": b_tpr}
    out["flip_table"] = flip_table(labels_eval, bias_matched, comb_scores)

    # ---- placebo 1: eval-shuffle (free -- same cell, permuted D) ----
    shuf_eval = []
    for s in range(args.n_shuffles):
        rng = np.random.default_rng(10_000 + 97 * seed + s)
        perm = rng.permutation(len(hat_D_c))
        sc = score_theta_arm(hat_L_c, hat_D_c[perm], c["theta"], c["stats"])
        shuf_eval.append(all_metrics(labels_eval, sc))
    out["shuffle_eval"] = _summarize_metric_list(shuf_eval)

    # ---- placebo 2: full-shuffle (re-selects on permuted crowding) ----
    # Costs extra eval cells whenever the permuted selection lands somewhere
    # new, hence the smaller default replicate count.
    shuf_full = []
    for s in range(args.n_full_shuffles):
        perm_D = shuffle_cache_D(calib_cache, seed=20_000 + 97 * seed + s)
        sh_arms = select_arms_from_cache(calib_cache, labels_calib,
                                         args.n_angles, hat_D_override=perm_D)
        sa = sh_arms["combined"]
        hL, hD, _, _ = eval_cache.get(sa["t"], sa["gamma"])
        rng = np.random.default_rng(30_000 + 97 * seed + s)
        hD_perm = hD[rng.permutation(len(hD))]
        sc = score_theta_arm(hL, hD_perm, sa["theta"], sa["stats"])
        shuf_full.append(all_metrics(labels_eval, sc))
    out["shuffle_full"] = _summarize_metric_list(shuf_full)

    out["calib_seconds"] = calib_secs
    out["eval_cells_queried"] = eval_cache.n_cells_queried
    return out


def _summarize_metric_list(rows):
    if not rows:
        return None
    arr = np.array(rows)  # (n, 3) = auc, asr, tpr
    return {"n": len(rows),
            "auc_mean": float(arr[:, 0].mean()), "auc_sd": float(arr[:, 0].std(ddof=1)) if len(rows) > 1 else 0.0,
            "asr_mean": float(arr[:, 1].mean()), "asr_sd": float(arr[:, 1].std(ddof=1)) if len(rows) > 1 else 0.0,
            "tpr_mean": float(arr[:, 2].mean()), "tpr_sd": float(arr[:, 2].std(ddof=1)) if len(rows) > 1 else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--data_root", type=str, default="./data")
    ap.add_argument("--split_path", type=str, required=True)
    ap.add_argument("--n_calib", type=int, default=1000,
                    help="per class; n=25 overfits badly, n=1000 was stable "
                         "in the DP experiments")
    ap.add_argument("--n_eval", type=int, default=5000)
    ap.add_argument("--q_ref_grid", type=int, nargs="+", default=[1, 10, 30],
                    help="total query cost per image per cell is q_ref+1")
    ap.add_argument("--t_grid", type=int, nargs="+",
                    default=[50, 70, 90, 110, 130, 150, 170, 190, 210, 230])
    ap.add_argument("--gamma_grid", type=float, nargs="+",
                    default=[0.05, 0.1, 0.2, 0.4, 0.6])
    ap.add_argument("--n_angles", type=int, default=16,
                    help="must be a multiple of 4 so the pure arms land on "
                         "the grid")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="perturbation-draw seeds; Reviewer A asked for "
                         "variability over these")
    ap.add_argument("--n_boot", type=int, default=1000,
                    help="bootstrap replicates for the TPR@1%%FPR CI")
    ap.add_argument("--n_shuffles", type=int, default=20,
                    help="eval-shuffle replicates (free: no extra queries)")
    ap.add_argument("--n_full_shuffles", type=int, default=5,
                    help="full-shuffle replicates (each may cost one extra "
                         "eval cell, so keep this small at large q_ref)")
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--split_seed", type=int, default=0,
                    help="fixes the calib/eval split; held CONSTANT across "
                         "--seeds so that seed-to-seed spread reflects "
                         "perturbation draws only, not a changing split")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default=None, help="write JSON here")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = UNet(T=args.T, ch=args.ch).to(device)
    load_checkpoint_flexible(args.checkpoint, model, device)
    model.eval()
    diffusion = GaussianDiffusion(model, T=args.T, device=device)

    def query_fn_factory(t):
        def query_fn(g_batch, aux_slice):  # unconditional: aux unused
            t_batch = torch.full((g_batch.shape[0],), t, dtype=torch.long, device=device)
            return diffusion.query_eps(g_batch, t_batch)
        return query_fn

    def sqrt_abar_t_fn(t):
        return diffusion.sqrt_alphas_bar[t].item()

    def sigma_t_fn(t):
        return diffusion.sqrt_one_minus_alphas_bar[t].item()

    # ---- data: split fixed by split_seed, independent of perturbation seed ----
    rng = np.random.default_rng(args.split_seed)
    _, _, member_idx, heldout_idx = get_member_heldout_loaders(
        args.data_root, args.split_path, dataset=args.dataset, batch_size=1,
        num_workers=0, for_training=False)
    base = get_train_split_noaug(args.data_root, dataset=args.dataset)

    def split_val_test(idx_array):
        perm = rng.permutation(len(idx_array))
        half = len(idx_array) // 2
        return np.array(idx_array)[perm[:half]], np.array(idx_array)[perm[half:]]

    m_calib_idx, m_eval_idx = split_val_test(member_idx)
    h_calib_idx, h_eval_idx = split_val_test(heldout_idx)
    m_calib_idx = rng.choice(m_calib_idx, size=min(args.n_calib, len(m_calib_idx)), replace=False)
    h_calib_idx = rng.choice(h_calib_idx, size=min(args.n_calib, len(h_calib_idx)), replace=False)
    m_eval_idx = rng.choice(m_eval_idx, size=min(args.n_eval, len(m_eval_idx)), replace=False)
    h_eval_idx = rng.choice(h_eval_idx, size=min(args.n_eval, len(h_eval_idx)), replace=False)

    x0_calib = torch.cat([torch.stack([base[i][0] for i in m_calib_idx]),
                          torch.stack([base[i][0] for i in h_calib_idx])], dim=0)
    x0_eval = torch.cat([torch.stack([base[i][0] for i in m_eval_idx]),
                         torch.stack([base[i][0] for i in h_eval_idx])], dim=0)
    labels_calib = np.concatenate([np.ones(len(m_calib_idx)), np.zeros(len(h_calib_idx))])
    labels_eval = np.concatenate([np.ones(len(m_eval_idx)), np.zeros(len(h_eval_idx))])

    print(f"Dataset: {args.dataset}   checkpoint: {args.checkpoint}")
    print(f"Calibration: {len(m_calib_idx)} member / {len(h_calib_idx)} held-out")
    print(f"Evaluation:  {len(m_eval_idx)} member / {len(h_eval_idx)} held-out")
    print(f"Grid: {len(args.t_grid)} t x {len(args.gamma_grid)} gamma "
          f"= {len(args.t_grid)*len(args.gamma_grid)} cells; "
          f"n_angles={args.n_angles}")
    print(f"Seeds: {args.seeds}\n")

    model_bundle = (query_fn_factory, sqrt_abar_t_fn, sigma_t_fn, device)
    data_bundle = (x0_calib, labels_calib, x0_eval, labels_eval)

    all_results = []
    for q_ref in args.q_ref_grid:
        for seed in args.seeds:
            print(f"=== q_ref={q_ref} (total queries={q_ref+1}), seed={seed} ===")
            r = run_one_seed(seed, args, model_bundle, data_bundle, q_ref)
            all_results.append(r)
            for name in ("bias_only", "crowd_only", "combined", "M"):
                a = r["arms"][name]
                print(f"  [{name:<10}] t={a['t']:>4} g={a['gamma']:<5} "
                      f"cfgs={a['n_configs']:<5} "
                      f"calibAUC={a['calib_auc']*100:6.2f}% | "
                      f"AUC={a['eval_auc']*100:6.2f}% ASR={a['eval_asr']*100:6.2f}% "
                      f"TPR@1%={a['eval_tpr']*100:6.2f}% "
                      f"[{a['tpr_ci'][0]*100:.2f}, {a['tpr_ci'][1]*100:.2f}] "
                      f"gap={a['calib_eval_gap']*100:+5.2f}pp")
            bm = r["bias_only_at_combined_cell"]
            print(f"  [bias@comb ] (matched cell, theta=pi only difference)   "
                  f"AUC={bm['eval_auc']*100:6.2f}% TPR@1%={bm['eval_tpr']*100:6.2f}%")
            for key in ("shuffle_eval", "shuffle_full"):
                s = r[key]
                if s:
                    print(f"  [{key:<10}] n={s['n']:<3} "
                          f"AUC={s['auc_mean']*100:6.2f}+-{s['auc_sd']*100:.2f}% "
                          f"TPR@1%={s['tpr_mean']*100:6.2f}+-{s['tpr_sd']*100:.2f}%")
            f = r["flip_table"]
            print(f"  [flip] non-members rescued by crowding: "
                  f"{f['nonmember_rescued_by_crowding']}/{f['n_nonmembers']}   "
                  f"members recovered: {f['member_recovered_by_crowding']}/{f['n_members']}   "
                  f"members lost: {f['member_lost_to_crowding']}   "
                  f"non-members introduced: {f['nonmember_introduced_by_crowding']}")
            print(f"  ({r['calib_seconds']:.1f}s calibration, "
                  f"{r['eval_cells_queried']} eval cells queried)\n")

    _print_summary(all_results, args)

    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "results": all_results}, fh, indent=2)
        print(f"\nWrote {args.out}")


def _print_summary(all_results, args):
    print("=" * 112)
    print(f"ACROSS-SEED SUMMARY  (mean +- sd over {len(args.seeds)} perturbation seeds)")
    print("=" * 112)
    header = (f"{'#Q':>4} {'arm':<12} {'cfgs':>6} | {'AUC':>14} {'ASR':>14} "
              f"{'TPR@1%FPR':>16} | {'calib-eval gap':>15}")
    print(header)
    print("-" * 112)
    for q_ref in args.q_ref_grid:
        rows = [r for r in all_results if r["q_ref"] == q_ref]
        if not rows:
            continue
        for name in ("bias_only", "crowd_only", "combined", "M"):
            vals = np.array([[r["arms"][name]["eval_auc"],
                              r["arms"][name]["eval_asr"],
                              r["arms"][name]["eval_tpr"],
                              r["arms"][name]["calib_eval_gap"]] for r in rows])
            m, s = vals.mean(axis=0), (vals.std(axis=0, ddof=1) if len(rows) > 1 else np.zeros(4))
            print(f"{q_ref+1:>4} {name:<12} {rows[0]['arms'][name]['n_configs']:>6} | "
                  f"{m[0]*100:>7.2f}+-{s[0]*100:<5.2f}% {m[1]*100:>7.2f}+-{s[1]*100:<5.2f}% "
                  f"{m[2]*100:>9.2f}+-{s[2]*100:<5.2f}% | {m[3]*100:>+13.2f}pp")
        for key in ("shuffle_eval", "shuffle_full"):
            vals = np.array([[r[key]["auc_mean"], r[key]["asr_mean"], r[key]["tpr_mean"]]
                             for r in rows if r[key]])
            if len(vals) == 0:
                continue
            m = vals.mean(axis=0)
            s = vals.std(axis=0, ddof=1) if len(vals) > 1 else np.zeros(3)
            print(f"{q_ref+1:>4} {key:<12} {'placebo':>6} | "
                  f"{m[0]*100:>7.2f}+-{s[0]*100:<5.2f}% {m[1]*100:>7.2f}+-{s[1]*100:<5.2f}% "
                  f"{m[2]*100:>9.2f}+-{s[2]*100:<5.2f}% | {'':>15}")
        print("-" * 112)
    print("=" * 112)
    print("Reading this table:")
    print("  combined > bias_only on EVAL      -> crowding adds signal beyond the")
    print("                                       MC-averaged bias estimate.")
    print("  combined > shuffle_full           -> the gain is crowding INFORMATION,")
    print("                                       not the larger search grid (that arm")
    print("                                       keeps the full grid, permuted signal).")
    print("  combined gap <= bias_only gap     -> the extra theta parameter is not")
    print("                                       overfitting the calibration split.")
    print("  If combined ~= bias_only anywhere, report it. A budget- or")
    print("  dataset-dependent story is defensible; an overclaimed one is not,")
    print("  and reviewers can rerun this script from the artifact.")
    print("=" * 112)


if __name__ == "__main__":
    main()
