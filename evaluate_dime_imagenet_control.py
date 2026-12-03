"""
ImageNet-scale DIME evaluation with a SAME-DISTRIBUTION non-member
control, plus the full ablation arms -- the experimental answer to
Reviewer A's core issue 2 (USENIX Security '27 Cycle 1):

    "Members come from ImageNet-1k while non-members come from
     ImageNetV2. Even with class stratification, a detector can exploit
     acquisition/distribution differences unrelated to training
     membership ... This experiment therefore does not currently validate
     membership inference at ImageNet scale without a same-distribution
     held-out control."

Guided Diffusion was trained on the ImageNet-1k TRAIN split, so the
ImageNet-1k VALIDATION split is a non-member set drawn from the same
distribution and the same acquisition pipeline, requiring no training.
Run with --nonmember_source val for the control and --nonmember_source v2
to reproduce the submitted setting; the only thing that differs between
the two runs is where the non-members come from.

RUN check_imagenet_label_alignment.py FIRST. If ImageFolder assigns
labels inconsistently across the two roots, a class-conditional model
gets scrambled conditioning on one side of the split and every number
below is uninterpretable.

Scope note: this script also reports the bias-only / crowding-only /
combined ablation arms, so the ImageNet row of the ablation table comes
from the same run. Keep the control question and the ablation question
separate when writing them up -- an ablation computed on a confounded
split answers nothing.

Usage:
    python evaluate_dime_imagenet_control.py \
        --checkpoint models/256x256_diffusion.pt \
        --imagenet1k_root ./data/imagenet1k \
        --control_root ./data/imagenet1k_val \
        --nonmember_source val \
        --q_ref_grid 1 10 --seeds 0 1 2 \
        --out results/imagenet_control/val.json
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
    LazyEvalCacheAux, BIAS_ONLY_THETA,
)

from guided_diffusion_adapter import load_guided_diffusion
# NOTE: load_imagenet_member_heldout / load_imagenet_member_control are
# imported lazily, inside the branches that use them. They live in a
# patched imagenet_data.py that the published repo does not carry, and
# the --split_file path (which is what the rebuttal experiments use)
# needs neither -- so a top-level import would break the common case for
# the sake of the legacy one.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--imagenet1k_root", type=str, default=None,
                    help="ImageNet-1k TRAIN split (members)")
    ap.add_argument("--nonmember_source", choices=["val", "v2"], default="val",
                    help="val = same-distribution control (ImageNet-1k val); "
                         "v2 = the submitted ImageNetV2 setting")
    ap.add_argument("--control_root", type=str, default=None,
                    help="ImageNet-1k VAL split, required when "
                         "--nonmember_source val")
    ap.add_argument("--imagenetv2_root", type=str, default=None,
                    help="required when --nonmember_source v2")
    ap.add_argument("--remap_numeric_control", action="store_true",
                    help="set if the non-member root uses unpadded numeric "
                         "class folder names (see check_imagenet_label_"
                         "alignment.py)")
    ap.add_argument("--max_per_side", type=int, default=None,
                    help="subsample the split to this many images per side "
                         "BEFORE the calib/eval halving. 5000/side at 256x256 "
                         "makes the baselines take days; 1000 is ample for a "
                         "chance-level control.")
    ap.add_argument("--split_file", type=str, default=None,
                    help="PREFERRED: a split built by "
                         "build_aligned_imagenet_split.py, with correct "
                         "class conditioning, matched class support and "
                         "balanced counts. Overrides --nonmember_source.")
    ap.add_argument("--n_per_class", type=int, default=3)
    ap.add_argument("--q_ref_grid", type=int, nargs="+", default=[1, 10])
    ap.add_argument("--t_grid", type=int, nargs="+",
                    default=[10, 50, 90, 130, 170, 190])
    ap.add_argument("--gamma_grid", type=float, nargs="+",
                    default=[0.05, 0.1, 0.2, 0.4, 0.6])
    ap.add_argument("--n_angles", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--n_shuffles", type=int, default=20)
    ap.add_argument("--n_full_shuffles", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--split_seed", type=int, default=2025)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if not args.split_file:
        if args.nonmember_source == "val" and not args.control_root:
            raise SystemExit("--control_root is required with --nonmember_source val")
        if args.nonmember_source == "v2" and not args.imagenetv2_root:
            raise SystemExit("--imagenetv2_root is required with --nonmember_source v2")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Non-member source: {args.nonmember_source.upper()}"
          f"{'  (SAME-DISTRIBUTION CONTROL)' if args.nonmember_source == 'val' else '  (submitted setting)'}\n")

    print("Loading class-conditional guided-diffusion checkpoint ...")
    diffusion = load_guided_diffusion(args.checkpoint, device=device, T=args.T)
    print("Loaded.\n")

    # Class labels are NOT passed as a query_eps keyword. The adapter's
    # EpsOnlyWrapper exposes a settable .current_labels attribute instead,
    # so attacks/*.py needed no signature changes; set it immediately
    # before each query and clear it after. This mirrors
    # evaluate_dime_imagenet.py exactly.
    model_wrapper = diffusion.model

    def query_fn_factory(t):
        def query_fn(g_batch, aux_slice):
            model_wrapper.current_labels = aux_slice
            t_batch = torch.full((g_batch.shape[0],), t, dtype=torch.long,
                                 device=device)
            with torch.no_grad():
                out = diffusion.query_eps(g_batch, t_batch)
            model_wrapper.current_labels = None
            return out
        return query_fn

    def sqrt_abar_t_fn(t):
        return diffusion.sqrt_alphas_bar[t].item()

    def sigma_t_fn(t):
        return diffusion.sqrt_one_minus_alphas_bar[t].item()

    if args.split_file:
        # Preferred path: a split built by build_aligned_imagenet_split.py,
        # with correct per-image class conditioning, matched class support
        # on both sides, and balanced counts. Build it once on CPU and
        # reuse it, so no GPU time goes to data preparation.
        blob = torch.load(args.split_file)
        mem_x, mem_y = blob["member_images"], blob["member_labels"]
        non_x, non_y = blob["nonmember_images"], blob["nonmember_labels"]
        print(f"Loaded prebuilt split: {args.split_file}")
        print(f"  {len(mem_x)} members / {len(non_x)} non-members over "
              f"{len(blob['classes'])} shared classes")
        print(f"  non-member source: {blob['meta']['nonmember_root']}")
    elif args.nonmember_source == "val":
        from imagenet_data import load_imagenet_member_control
        mem_x, mem_y, non_x, non_y = load_imagenet_member_control(
            args.imagenet1k_root, args.control_root,
            n_per_class=args.n_per_class, seed=args.split_seed,
            remap_numeric_control=args.remap_numeric_control)
    else:
        from imagenet_data import load_imagenet_member_heldout
        mem_x, mem_y, non_x, non_y = load_imagenet_member_heldout(
            args.imagenet1k_root, args.imagenetv2_root,
            n_per_class=args.n_per_class, seed=args.split_seed)

    rng = np.random.default_rng(args.split_seed)

    if args.max_per_side and args.max_per_side < len(mem_x):
        keep_m = rng.permutation(len(mem_x))[: args.max_per_side]
        keep_h = rng.permutation(len(non_x))[: args.max_per_side]
        mem_x, mem_y = mem_x[keep_m], mem_y[keep_m]
        non_x, non_y = non_x[keep_h], non_y[keep_h]
        print(f"subsampled to {len(mem_x)} per side (--max_per_side)")

    def split_half(n):
        perm = rng.permutation(n)
        return perm[: n // 2], perm[n // 2:]

    mc, me = split_half(len(mem_x))
    hc, he = split_half(len(non_x))
    x0_calib = torch.cat([mem_x[mc], non_x[hc]], dim=0)
    aux_calib = torch.cat([mem_y[mc], non_y[hc]], dim=0)
    x0_eval = torch.cat([mem_x[me], non_x[he]], dim=0)
    aux_eval = torch.cat([mem_y[me], non_y[he]], dim=0)
    labels_calib = np.concatenate([np.ones(len(mc)), np.zeros(len(hc))])
    labels_eval = np.concatenate([np.ones(len(me)), np.zeros(len(he))])
    print(f"Calibration: {len(mc)} member / {len(hc)} non-member")
    print(f"Evaluation:  {len(me)} member / {len(he)} non-member\n")

    all_results = []
    for q_ref in args.q_ref_grid:
        for seed in args.seeds:
            print(f"=== q_ref={q_ref} (total queries={q_ref+1}), seed={seed} ===")
            torch.manual_seed(seed)
            t0 = time.time()
            cache = build_cache(query_fn_factory, x0_calib, sqrt_abar_t_fn,
                                sigma_t_fn, args.t_grid, args.gamma_grid,
                                q_ref, device, args.batch_size,
                                aux_batch=aux_calib)
            arms = select_arms_from_cache(cache, labels_calib, args.n_angles)
            ev = LazyEvalCacheAux(query_fn_factory, x0_eval, sqrt_abar_t_fn,
                                  sigma_t_fn, q_ref, device, args.batch_size,
                                  aux_eval=aux_eval)

            rec = {"seed": seed, "q_ref": q_ref, "total_query": q_ref + 1,
                   "nonmember_source": args.nonmember_source, "arms": {}}
            for name in ("bias_only", "crowd_only", "combined", "M"):
                a = arms[name]
                hL, hD, _, sg = ev.get(a["t"], a["gamma"])
                if name == "M":
                    sc = score_M_arm(hL, hD, sg, a["mean"], a["std"], a["sign"])
                else:
                    sc = score_theta_arm(hL, hD, a["theta"], a["stats"])
                auc, asr, tpr = all_metrics(labels_eval, sc)
                lo, hi = bootstrap_tpr_ci(labels_eval, sc, n_boot=args.n_boot,
                                          seed=seed)
                rec["arms"][name] = {
                    "t": int(a["t"]), "gamma": float(a["gamma"]),
                    "calib_auc": float(a["auc"]), "eval_auc": auc,
                    "eval_asr": asr, "eval_tpr": tpr, "tpr_ci": [lo, hi],
                    "calib_eval_gap": float(a["auc"]) - auc}
                print(f"  [{name:<10}] t={a['t']:>4} g={a['gamma']:<5} "
                      f"calibAUC={a['auc']*100:6.2f}% | AUC={auc*100:6.2f}% "
                      f"ASR={asr*100:6.2f}% TPR@1%={tpr*100:6.2f}% "
                      f"[{lo*100:.2f}, {hi*100:.2f}]")

            c = arms["combined"]
            hL, hD, _, _ = ev.get(c["t"], c["gamma"])
            comb = score_theta_arm(hL, hD, c["theta"], c["stats"])
            bias = score_theta_arm(hL, hD, BIAS_ONLY_THETA, c["stats"])
            rec["flip_table"] = flip_table(labels_eval, bias, comb)

            shuf = []
            for s in range(args.n_shuffles):
                r2 = np.random.default_rng(10_000 + 97 * seed + s)
                sc = score_theta_arm(hL, hD[r2.permutation(len(hD))],
                                     c["theta"], c["stats"])
                shuf.append(all_metrics(labels_eval, sc))
            arr = np.array(shuf)
            rec["shuffle_eval"] = {"auc_mean": float(arr[:, 0].mean()),
                                   "tpr_mean": float(arr[:, 2].mean())}
            print(f"  [shuffle   ] AUC={arr[:,0].mean()*100:6.2f}% "
                  f"TPR@1%={arr[:,2].mean()*100:6.2f}%")
            print(f"  ({time.time()-t0:.1f}s, {ev.n_cells_queried} eval cells)\n")
            all_results.append(rec)

    print("=" * 96)
    print(f"SUMMARY -- non-members from {args.nonmember_source.upper()}"
          f"   (mean +- sd over {len(args.seeds)} seeds)")
    print("=" * 96)
    print(f"{'#Q':>4} {'arm':<12} | {'AUC':>15} {'ASR':>15} {'TPR@1%FPR':>17}")
    print("-" * 96)
    for q_ref in args.q_ref_grid:
        rows = [r for r in all_results if r["q_ref"] == q_ref]
        for name in ("bias_only", "crowd_only", "combined", "M"):
            v = np.array([[r["arms"][name]["eval_auc"], r["arms"][name]["eval_asr"],
                           r["arms"][name]["eval_tpr"]] for r in rows])
            m = v.mean(axis=0)
            s = v.std(axis=0, ddof=1) if len(rows) > 1 else np.zeros(3)
            print(f"{q_ref+1:>4} {name:<12} | {m[0]*100:>8.2f}+-{s[0]*100:<5.2f}% "
                  f"{m[1]*100:>8.2f}+-{s[1]*100:<5.2f}% "
                  f"{m[2]*100:>10.2f}+-{s[2]*100:<5.2f}%")
        print("-" * 96)
    print("Interpreting this against the ImageNetV2 run:")
    print("  control AUC near the V2 AUC  -> the V2 result was measuring")
    print("     membership after all, and Reviewer A's confound is bounded.")
    print("  control AUC near chance      -> the V2 result was substantially")
    print("     dataset identity. Say so, and rescope the ImageNet claim to a")
    print("     scalability demonstration rather than a membership result.")
    print("  Either way this is the first ImageNet-scale diffusion MIA number")
    print("  with a same-distribution control; that framing is worth keeping.")
    print("=" * 96)

    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "results": all_results}, fh, indent=2)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
