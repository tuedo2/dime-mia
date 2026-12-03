"""
Takes the first N images per side from a split file, deterministically.

Why this exists: the quick ImageNet run fine-tunes on side A and then
attacks with side A as members. If the fine-tuning script and the
evaluation script each subsampled independently, the "members" scored at
evaluation would not be the images the model was actually fine-tuned on,
and the whole experiment would be silently meaningless. Writing one
smaller split file that BOTH steps read removes that failure mode.

Selection is the first N after a seeded permutation, so it is
reproducible and class-spread (the parent split is ordered by class, so a
permutation is needed to avoid taking only the first N classes).

Usage:
    python subset_split.py --in data/v2_selfsplit.pt \
        --n_per_side 500 --out data/v2_quick500.pt
"""
import argparse

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--n_per_side", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    blob = torch.load(args.inp)
    mx, my = blob["member_images"], blob["member_labels"]
    nx, ny = blob["nonmember_images"], blob["nonmember_labels"]
    n = min(args.n_per_side, len(mx), len(nx))

    rng = np.random.default_rng(args.seed)
    km = np.sort(rng.permutation(len(mx))[:n])
    kn = np.sort(rng.permutation(len(nx))[:n])

    out = dict(blob)
    out["member_images"], out["member_labels"] = mx[km], my[km]
    out["nonmember_images"], out["nonmember_labels"] = nx[kn], ny[kn]
    out["classes"] = sorted(set(my[km].tolist()))
    out["meta"] = dict(blob.get("meta", {}))
    out["meta"].update({"subset_of": args.inp, "n_per_side": n,
                        "subset_seed": args.seed})

    torch.save(out, args.out)
    print(f"{args.inp}: {len(mx)} per side -> {args.out}: {n} per side")
    print(f"  members    : {tuple(out['member_images'].shape)}")
    print(f"  non-members: {tuple(out['nonmember_images'].shape)}")
    print(f"  distinct classes represented: {len(out['classes'])}")
    print("\nBoth the fine-tune and the evaluation must be pointed at this")
    print("file, so that the images scored as members are exactly the ones")
    print("fine-tuned on.")


if __name__ == "__main__":
    main()
