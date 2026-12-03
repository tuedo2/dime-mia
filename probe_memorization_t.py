"""
Cheapest possible answer to "did this checkpoint memorise its members, and
at which diffusion timestep does that show?"

One network pass per image per timestep -- the plain loss attack, no probes,
no Hutchinson trace, no grid search. At 2000 images and 9 timesteps that is
18k passes -- well under an hour on one 24 GB GPU, against several hours
for a single DIME arm at the same sample size.

Why this is the right first measurement:

  * DIME's t was selected at a 2-query noise floor, where the selection
    carries no information. If differential fit lives at t=400, a run
    pinned to t=130 cannot see it no matter how many probes it averages.
  * The loss attack is a LOWER BOUND on what is extractable. If per-image
    loss separates members from non-members, memorisation demonstrably
    happened and any DIME null is a statement about DIME. If loss is flat
    at every t, the fine-tune is the limiting factor and no amount of
    attack engineering will produce a number.

Noise is paired: member i and non-member i get the SAME epsilon draw at the
same t, which removes the shared noise term from the paired comparison and
buys a substantially tighter effect-size estimate than independent draws.
"""
import argparse, json, math, time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from guided_diffusion_adapter import load_guided_diffusion


def schedule(diffusion, T=1000, beta_1=1e-4, beta_T=0.02, device="cuda"):
    """Prefer the diffusion object's own buffers so the probe cannot drift
    from the attack; fall back to the known linear schedule."""
    sab = getattr(diffusion, "sqrt_alphas_bar", None)
    somab = getattr(diffusion, "sqrt_one_minus_alphas_bar", None)
    if sab is not None and somab is not None:
        return sab, somab, "diffusion buffers"
    betas = torch.linspace(beta_1, beta_T, T, dtype=torch.float64, device=device)
    abar = torch.cumprod(1.0 - betas, dim=0)
    return (abar.sqrt().float(), (1.0 - abar).sqrt().float(),
            "recomputed linear schedule")


@torch.no_grad()
def eps_mse(diffusion, x0, y, t, sqrt_ab, sqrt_1mab, batch_size, device, gen):
    """Per-image || eps - eps_hat(x_t, t) ||^2 / d, with the epsilon draw
    fixed by `gen` so it is reproducible and shareable across pools."""
    n = x0.shape[0]
    out = torch.empty(n, dtype=torch.float64)
    t_scalar = int(t)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = x0[s:e].to(device)
        eps = torch.randn(xb.shape, generator=gen, device=device, dtype=xb.dtype)
        xt = sqrt_ab[t_scalar] * xb + sqrt_1mab[t_scalar] * eps
        tt = torch.full((e - s,), t_scalar, device=device, dtype=torch.long)
        diffusion.model.current_labels = y[s:e].to(device) if y is not None else None
        pred = diffusion.model(xt, tt)
        diffusion.model.current_labels = None
        d = eps[0].numel()
        out[s:e] = ((eps - pred) ** 2).flatten(1).sum(1).double().cpu() / d
    return out.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--t_grid", type=int, nargs="+",
                    default=[10, 30, 60, 100, 150, 200, 300, 400, 600])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_per_side", type=int, default=None,
                    help="subsample each pool; omit to use the whole split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading checkpoint {args.checkpoint} ...", flush=True)
    diffusion = load_guided_diffusion(args.checkpoint, device=dev)
    sqrt_ab, sqrt_1mab, src = schedule(diffusion, device=dev)
    print(f"Loaded. Schedule from: {src}\n", flush=True)

    blob = torch.load(args.split_file)
    mx, my = blob["member_images"], blob["member_labels"]
    nx, ny = blob["nonmember_images"], blob["nonmember_labels"]
    if args.max_per_side and args.max_per_side < len(mx):
        rng = np.random.default_rng(args.seed)
        km = rng.permutation(len(mx))[: args.max_per_side]
        kn = rng.permutation(len(nx))[: args.max_per_side]
        mx, my, nx, ny = mx[km], my[km], nx[kn], ny[kn]
    n = min(len(mx), len(nx))
    mx, my, nx, ny = mx[:n], my[:n], nx[:n], ny[:n]
    print(f"{n} members / {n} non-members, {len(args.t_grid)} timesteps "
          f"-> {2 * n * len(args.t_grid):,} passes", flush=True)

    null_sd = math.sqrt((2 * n + 1) / (12 * n * n)) * 100
    print(f"null SD of AUC at n={n}/side = {null_sd:.2f}pp; "
          f"|AUC-50| > {2*null_sd:.2f}pp is a 2-sigma effect\n", flush=True)

    labels = np.concatenate([np.ones(n), np.zeros(n)])
    rows = []
    print(f"{'t':>5} {'AUC':>8} {'z':>7} {'memMSE':>10} {'nonMSE':>10} "
          f"{'paired d':>9} {'t-stat':>8}", flush=True)
    print("-" * 64, flush=True)
    for t in args.t_grid:
        t0 = time.time()
        # same epsilon draws for both pools at this t
        g = torch.Generator(device=dev); g.manual_seed(args.seed * 100003 + t)
        lm = eps_mse(diffusion, mx, my, t, sqrt_ab, sqrt_1mab, args.batch_size, dev, g)
        g = torch.Generator(device=dev); g.manual_seed(args.seed * 100003 + t)
        ln = eps_mse(diffusion, nx, ny, t, sqrt_ab, sqrt_1mab, args.batch_size, dev, g)
        # member = lower loss, so score with -loss
        auc = roc_auc_score(labels, -np.concatenate([lm, ln])) * 100
        diff = ln - lm                      # positive => members fit better
        sd = diff.std(ddof=1)
        tstat = diff.mean() / (sd / math.sqrt(n)) if sd > 0 else 0.0
        rows.append(dict(t=t, auc=auc, mem_mse=float(lm.mean()),
                         non_mse=float(ln.mean()), paired_d=float(diff.mean() / sd)
                         if sd > 0 else 0.0, tstat=float(tstat),
                         secs=time.time() - t0))
        print(f"{t:>5} {auc:>7.2f}% {(auc-50)/null_sd:>+7.2f} "
              f"{lm.mean():>10.5f} {ln.mean():>10.5f} "
              f"{rows[-1]['paired_d']:>+9.3f} {tstat:>+8.2f}", flush=True)

    best = max(rows, key=lambda r: abs(r["auc"] - 50))
    print("\n" + "=" * 64)
    print(f"strongest timestep: t={best['t']}  AUC={best['auc']:.2f}%  "
          f"paired t={best['tstat']:+.2f}")
    if abs(best["tstat"]) < 2:
        print("VERDICT: no detectable differential fit at any timestep.")
        print("  The fine-tune, not the attack, is the limiting factor.")
        print("  Attacking this checkpoint harder cannot produce a number;")
        print("  retrain with a stronger memorisation regime first.")
    else:
        print("VERDICT: memorisation IS present and concentrated near "
              f"t={best['t']}.")
        print(f"  Point DIME's t_grid there rather than at the old t=130.")
        print("  A DIME null against this would be a claim about DIME.")
    print("=" * 64)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(checkpoint=args.checkpoint, n_per_side=n,
                           null_sd_pp=null_sd, rows=rows), f, indent=2)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
