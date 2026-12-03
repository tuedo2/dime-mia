"""
Fine-tunes the class-conditional Guided Diffusion (ADM) 256x256 checkpoint
on the MEMBER half of a V2 self-split, producing a model whose membership
ground truth is exact by construction.

This is the construction Reviewer A asked for (USENIX Sec '27 Cycle 1):

    "please construct members and non-members from the same
     data-generating distribution (for example, by training or
     fine-tuning a model on a known subset and reserving a disjoint
     subset)"

After fine-tuning:
    members     = side A of the split (seen during fine-tuning)
    non-members = side B (never seen; same source, same classes, same
                  preprocessing, equal count)
No dataset shift between the sides, and no dependence on what Guided
Diffusion's original training set contained.

WHY THIS DOES NOT USE guided_diffusion.train_util
--------------------------------------------------
OpenAI's TrainLoop reaches dist_util, which imports mpi4py at module
level, which needs a real libmpi present on the system. On a cluster that
comes from an environment module, and `pip install mpi4py` installs the
bindings without the library -- hence "RuntimeError: cannot load MPI
library". This is a single-GPU fine-tune, so MPI buys nothing. This
script implements the training loop directly and imports only
guided_diffusion.script_util, which does not pull in dist_util, logger,
blobfile or mpi4py.

Everything TrainLoop provided that matters here is reproduced:
  * gradient accumulation over microbatches
  * an EMA copy of the weights, saved alongside the raw weights as
    ema_0.9999_<step>.pt (the filename keeps ADM's convention regardless
    of the --ema_rate actually used)
  * mixed precision via torch.amp rather than ADM's custom fp16 utility,
    so master weights stay fp32 (more stable than convert_to_fp16)
  * periodic checkpointing

Checkpoints are written at intervals on purpose: how far you fine-tune
controls how much the model memorises and therefore how easy the attack
is. DECIDE THE REPORTING CHECKPOINT BEFORE LOOKING AT ATTACK NUMBERS.
A fixed number of epochs, stated plainly, is defensible; picking the
fine-tuning length that maximises your attack is exactly the kind of
tuning Reviewer A is already suspicious of.

Usage:
    python finetune_adm_v2.py \
        --split_file data/v2_selfsplit.pt \
        --checkpoint models/256x256_diffusion.pt \
        --out_dir models/adm_v2_finetuned \
        --gd_repo ./guided-diffusion \
        --epochs 20 --batch_size 8 --microbatch 2 --lr 1e-5
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch


# ADM released 256x256 class-conditional configuration. use_fp16 stays
# False deliberately: we use torch.amp autocast instead, so master
# weights remain fp32.
ADM_256_COND = dict(
    image_size=256, num_channels=256, num_res_blocks=2,
    num_head_channels=64, attention_resolutions="32,16,8",
    resblock_updown=True, use_scale_shift_norm=True,
    class_cond=True, learn_sigma=True,
    diffusion_steps=1000, noise_schedule="linear",
    use_fp16=False,
)


def build_model(gd_repo, checkpoint, device):
    if gd_repo:
        sys.path.insert(0, gd_repo)
    # script_util imports only unet / gaussian_diffusion / respace --
    # no dist_util, so no MPI.
    from guided_diffusion.script_util import (
        model_and_diffusion_defaults, create_model_and_diffusion)

    # ---- autocast-safe gradient checkpointing -------------------------
    # guided_diffusion's AttentionBlock calls checkpoint(..., True) with
    # the flag HARDCODED, so attention blocks use gradient checkpointing
    # whatever use_checkpoint says. Their CheckpointFunction does not
    # preserve the autocast state into the backward recomputation, so
    # under torch.amp the recomputed forward sees half activations
    # against fp32 weights:
    #     RuntimeError: Input type (c10::Half) and bias type (float)
    #                   should be the same
    # torch.utils.checkpoint with use_reentrant=False restores autocast
    # correctly, and keeps the memory saving. unet.py did
    # `from .nn import checkpoint`, so the name must be rebound on the
    # unet module, not on nn.
    import guided_diffusion.unet as _gd_unet
    from torch.utils.checkpoint import checkpoint as _torch_ckpt

    def _autocast_safe_checkpoint(func, inputs, params, flag):
        if flag:
            return _torch_ckpt(func, *inputs, use_reentrant=False)
        return func(*inputs)

    _gd_unet.checkpoint = _autocast_safe_checkpoint

    cfg = model_and_diffusion_defaults()
    cfg.update(ADM_256_COND)
    model, diffusion = create_model_and_diffusion(**cfg)

    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded {checkpoint}")
    print(f"  missing keys    : {len(missing)}")
    print(f"  unexpected keys : {len(unexpected)}")
    if missing:
        print(f"  missing[:5]     : {list(missing)[:5]}")
    if unexpected:
        print(f"  unexpected[:5]  : {list(unexpected)[:5]}")
    if len(missing) > 10:
        raise SystemExit(
            "too many missing keys -- ADM_256_COND does not match this "
            "checkpoint. Check which ADM release you have.")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  parameters      : {n_params/1e6:.1f}M")
    return model.to(device), diffusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_file", required=True,
                    help="from build_v2_selfsplit.py; side A is fine-tuned on")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gd_repo", default=None,
                    help="directory CONTAINING guided_diffusion/, if it is "
                         "not already importable")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=8,
                    help="effective batch, split into --microbatch chunks")
    ap.add_argument("--microbatch", type=int, default=2,
                    help="lower this first if you hit OOM")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--ema_rate", type=float, default=0.9999)
    ap.add_argument("--save_interval", type=int, default=1000)
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--no_amp", action="store_true",
                    help="disable mixed precision (slower, more memory)")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    blob = torch.load(args.split_file)
    images = blob["member_images"]        # side A -- the future members
    labels = blob["member_labels"]
    n = len(images)
    steps_per_epoch = max(1, n // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    print(f"fine-tuning on {n} images over {len(blob['classes'])} classes")
    print(f"side B ({len(blob['nonmember_images'])} images) is held out and "
          f"never seen here")
    print(f"{steps_per_epoch} steps/epoch x {args.epochs} epochs = "
          f"{total_steps} steps")
    print(f"batch {args.batch_size} (microbatch {args.microbatch}), "
          f"lr {args.lr}, ema {args.ema_rate}\n")

    model, diffusion = build_model(args.gd_repo, args.checkpoint, device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    use_amp = (not args.no_amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"mixed precision: {'on' if use_amp else 'off'}\n")

    # EMA shadow weights, kept in fp32.
    ema = copy.deepcopy(model.state_dict())
    for k in ema:
        if ema[k].dtype.is_floating_point:
            ema[k] = ema[k].detach().clone().float()

    @torch.no_grad()
    def ema_update():
        msd = model.state_dict()
        for k, v in ema.items():
            if v.dtype.is_floating_point:
                v.mul_(args.ema_rate).add_(msd[k].detach().float(),
                                           alpha=1.0 - args.ema_rate)
            else:
                v.copy_(msd[k])

    def save(step):
        path = os.path.join(args.out_dir, f"ema_0.9999_{step:06d}.pt")
        torch.save({k: (v.half() if v.dtype.is_floating_point else v)
                    for k, v in ema.items()}, path)
        torch.save(model.state_dict(),
                   os.path.join(args.out_dir, f"model_{step:06d}.pt"))
        print(f"  saved {path}", flush=True)

    gen = torch.Generator().manual_seed(args.seed)
    T = diffusion.num_timesteps
    step, t0, running = 0, time.time(), []
    logf = open(os.path.join(args.out_dir, "train_log.jsonl"), "a")

    for epoch in range(args.epochs):
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n - args.batch_size + 1, args.batch_size):
            idx = perm[s:s + args.batch_size]
            opt.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for ms in range(0, len(idx), args.microbatch):
                sub = idx[ms:ms + args.microbatch]
                x = images[sub].to(device, non_blocking=True)
                y = labels[sub].to(device, non_blocking=True)
                # Uniform timestep sampling: avoids importing
                # guided_diffusion.resample, and matches how the released
                # models were trained.
                t = torch.randint(0, T, (x.shape[0],), device=device,
                                  dtype=torch.long)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    losses = diffusion.training_losses(
                        model, x, t, model_kwargs={"y": y})
                    loss = losses["loss"].mean() * (len(sub) / len(idx))
                scaler.scale(loss).backward()
                batch_loss += loss.item()

            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               args.grad_clip)
            scaler.step(opt)
            scaler.update()
            ema_update()
            step += 1
            running.append(batch_loss)

            if step % args.log_interval == 0:
                avg = float(np.mean(running[-args.log_interval:]))
                el = max(time.time() - t0, 1e-9)
                rec = dict(step=step, epoch=epoch, loss=avg,
                           it_per_s=step / el,
                           eta_hours=(total_steps - step) / (step / el) / 3600)
                print(f"step {step}/{total_steps}  epoch {epoch}  "
                      f"loss {avg:.4f}  {rec['it_per_s']:.2f} it/s  "
                      f"eta {rec['eta_hours']:.2f}h", flush=True)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()

            if step % args.save_interval == 0:
                save(step)

    save(step)
    logf.close()
    print(f"\ndone -- {step} steps in {(time.time()-t0)/3600:.2f}h")
    print(f"checkpoints in {args.out_dir}")
    print("The reported results attack the RAW weights (model_<step>.pt),")
    print("not the EMA copy: the raw weights are what the optimiser actually")
    print("fitted, which is the right target for a memorisation claim. At")
    print("--ema_rate 0.99 the EMA half-life is ~69 steps, so after a few")
    print("thousand steps the two are nearly identical in any case.")
    print("Next: evaluate_dime_imagenet_control.py (DIME) and")
    print("evaluate_imagenet.py --split_file ... (baselines).")


if __name__ == "__main__":
    main()
