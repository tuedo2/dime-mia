"""
Builds a member/non-member split from ImageNetV2 ALONE, by splitting each
class's images into two disjoint halves.

Why this replaces the ImageNet-1k vs ImageNetV2 construction
-------------------------------------------------------------
The submitted ImageNet experiment drew members from an ImageNet-1k pool
and non-members from ImageNetV2. That construction had three problems
(wrong class conditioning for non-members, mismatched class support, and
the distribution shift Reviewer A raised), and repairing it requires
knowing exactly which images are in Guided Diffusion's training set --
which the data on disk does not tell us.

Splitting V2 against itself sidesteps all of it:

  * Same source, same acquisition pipeline, same preprocessing on both
    sides, so there is no distribution shift to confound membership.
  * Exactly balanced: the same number of images per class on each side.
  * Labels are exact. V2's folder names ARE the class indices; the only
    defect in the original pipeline was that torchvision's ImageFolder
    sorts folder names as strings ("0", "1", "10", "100", ...) and threw
    that information away. int(folder_name) recovers it.

Two experiments use this file:

  NEGATIVE CONTROL -- run the attacks on the public ADM checkpoint, which
    trained on neither half. The correct answer is chance. Any
    above-chance result would mean the attack responds to something other
    than membership, which is exactly what Reviewer A suspected of the
    ImageNetV2 construction.

  POSITIVE RESULT -- fine-tune the checkpoint on the member half
    (finetune_adm_v2.py), then attack. Ground truth is exact because we
    created it. This is the construction Reviewer A asked for: "training
    or fine-tuning a model on a known subset and reserving a disjoint
    subset".

Preprocessing matches the submitted pipeline (bicubic resize, center
crop, scale to [-1, 1]) so it is not a new variable.

Usage:
    python build_v2_selfsplit.py \
        --v2_root /projects/bgyg/tdo5/diff-mia/ImageNetV2-matched-frequency \
        --n_per_class 5 \
        --out data/v2_selfsplit.pt
"""
import argparse
import json
import os
import random

import torch
import torchvision.transforms as T
from PIL import Image

_IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".tif", ".tiff", ".webp")


def base_transform(image_size=256):
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Lambda(lambda x: x * 2.0 - 1.0),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2_root", required=True)
    ap.add_argument("--n_per_class", type=int, default=5,
                    help="images per class per SIDE; V2 has 10 per class, "
                         "so 5 uses everything with no overlap")
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    class_dirs = sorted(e.path for e in os.scandir(args.v2_root) if e.is_dir())
    if not class_dirs:
        raise SystemExit(f"no class subfolders under {args.v2_root}")

    # V2 folder names are the class indices. Verify that before trusting it.
    names = [os.path.basename(d) for d in class_dirs]
    if not all(n.isdigit() for n in names):
        raise SystemExit(
            "expected numeric class folder names in the V2 root; got e.g. "
            f"{names[:5]}. The ImageNetV2 matched-frequency release uses "
            "numeric folder names; if yours are WNIDs (n01440764/...), you "
            "have a different distribution of the dataset and will need to "
            "map WNIDs to class indices before building the split.")
    print(f"{len(class_dirs)} class folders, names are numeric class indices "
          f"(e.g. {names[:5]})")
    print("NOTE: labels come from int(folder_name), NOT from ImageFolder's "
          "lexicographic ordering -- that ordering is what mislabelled 988 "
          "of 1000 classes in the submitted pipeline.\n")

    rng = random.Random(args.seed)
    tx = base_transform(args.image_size)

    mem_x, mem_y, non_x, non_y, used_classes = [], [], [], [], []
    skipped = []
    for i, d in enumerate(class_dirs):
        cls = int(os.path.basename(d))
        paths = sorted(e.path for e in os.scandir(d)
                       if e.is_file() and e.name.lower().endswith(_IMG_EXT))
        if len(paths) < 2 * args.n_per_class:
            skipped.append((cls, len(paths)))
            continue
        rng.shuffle(paths)
        a = paths[:args.n_per_class]
        b = paths[args.n_per_class:2 * args.n_per_class]
        assert not (set(a) & set(b)), "halves overlap"
        ok = True
        ta, tb = [], []
        for p in a:
            try:
                with Image.open(p) as im:
                    ta.append(tx(im.convert("RGB")))
            except Exception as e:
                print(f"  skipped {p}: {e}"); ok = False
        for p in b:
            try:
                with Image.open(p) as im:
                    tb.append(tx(im.convert("RGB")))
            except Exception as e:
                print(f"  skipped {p}: {e}"); ok = False
        if not ok or len(ta) != args.n_per_class or len(tb) != args.n_per_class:
            skipped.append((cls, len(paths)))
            continue
        mem_x.extend(ta); mem_y.extend([cls] * len(ta))
        non_x.extend(tb); non_y.extend([cls] * len(tb))
        used_classes.append(cls)
        if i % 100 == 0:
            print(f"  class {i}/{len(class_dirs)}", flush=True)

    mem_x = torch.stack(mem_x); non_x = torch.stack(non_x)
    mem_y = torch.tensor(mem_y, dtype=torch.long)
    non_y = torch.tensor(non_y, dtype=torch.long)

    print(f"\nSide A (members-to-be) : {tuple(mem_x.shape)}")
    print(f"Side B (non-members)   : {tuple(non_x.shape)}")
    print(f"classes used           : {len(used_classes)}")
    if skipped:
        print(f"classes skipped        : {len(skipped)} "
              f"(too few images; e.g. {skipped[:5]})")
    assert len(mem_x) == len(non_x), "sides must be balanced"
    assert sorted(set(mem_y.tolist())) == sorted(set(non_y.tolist())), \
        "class support must match across sides"
    assert mem_y.min() >= 0 and mem_y.max() <= 999, "labels out of range"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({
        "member_images": mem_x, "member_labels": mem_y,
        "nonmember_images": non_x, "nonmember_labels": non_y,
        "classes": used_classes,
        "meta": {"source": "imagenetv2-selfsplit",
                 "v2_root": args.v2_root,
                 "nonmember_root": args.v2_root + " (disjoint half)",
                 "n_per_class_per_side": args.n_per_class,
                 "image_size": args.image_size, "seed": args.seed},
    }, args.out)
    print(f"\nWrote {args.out}")
    print("Side A becomes members only AFTER fine-tuning on it. On the "
          "stock checkpoint this file is a NEGATIVE CONTROL and the "
          "expected AUC is 50%.")


if __name__ == "__main__":
    main()
