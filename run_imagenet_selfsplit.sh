#!/usr/bin/env bash
#
# The ImageNet self-split membership experiment, end to end.
#
# Members and non-members are two disjoint halves of ImageNetV2, so they are
# identically distributed by construction. The stock Guided Diffusion
# checkpoint saw neither half, so attacking it is a negative control: any
# above-chance result there would indicate a flaw in the split rather than
# membership leakage. We then fine-tune that same checkpoint on side A and
# re-run the identical attacks. Same images, same attacks, same search; the
# only difference is whether the model was fine-tuned on side A. Chance on
# the stock checkpoint plus above-chance on the fine-tuned one attributes
# the signal to membership. Either number alone is much weaker.
#
# Usage, from the repository root, with the "mia" environment active:
#
#   V2_ROOT=/path/to/imagenetv2-matched-frequency-format-val \
#   GD_REPO=/path/to/guided-diffusion \
#   bash run_imagenet_selfsplit.sh
#
# Long-running: consider `nohup ... &` or a terminal multiplexer, and
# `2>&1 | tee run.log` to keep the output.
#
# The defaults below are the configuration that produced the reported
# numbers. Earlier, weaker settings (2 images per class, 12 epochs,
# lr 2e-5) produced a null result at every timestep; see the README section
# on this experiment for why.

set -euo pipefail
export PYTHONUNBUFFERED=1

# ---------------------------------------------------------------- inputs
V2_ROOT=${V2_ROOT:?set V2_ROOT to the ImageNetV2 matched-frequency directory}
GD_REPO=${GD_REPO:-}       # required by the fine-tune stage only
CKPT=${CKPT:-models/256x256_diffusion.pt}

# ----------------------------------------------------------------- knobs
# One image per class per side. With a class-conditional model this makes
# the member image the unique training example for its conditional, which
# is the strongest memorisation pressure available and is the few-shot
# fine-tuning regime seen in practice. It is deliberately an easy regime:
# the fine-tuned figures are upper bounds, not estimates of what a
# realistically trained model leaks.
N_PER_CLASS=${N_PER_CLASS:-1}        # -> 1000 per side
N_PER_SIDE=${N_PER_SIDE:-250}        # narrowed subset actually attacked

# Fine-tune. lr 2e-4 sits just under the stability ceiling: at 5e-4 the
# model diverges (member and non-member loss both exceed the loss of
# predicting zero). 400 epochs over 250 images at batch 8 is 12400 steps.
EPOCHS=${EPOCHS:-400}
BATCH=${BATCH:-8}
MICROBATCH=${MICROBATCH:-2}          # lower to 1 if training OOMs
LR=${LR:-2e-4}
SAVE_EVERY=${SAVE_EVERY:-2000}

# Attack the step-4000 checkpoint, NOT the final one. By step 4000 each
# image has been seen ~128 times and the plain loss attack reaches ~69%
# AUC, which leaves the baselines unsaturated and the comparison between
# methods meaningful. Later checkpoints drive every attack to ~99-100% AUC,
# where no method can be distinguished from any other.
ATTACK_STEP=${ATTACK_STEP:-4000}

# Attack budget. Total query cost per image is Q_REF+1, reported as #Query.
Q_REF=${Q_REF:-30}
# Two timesteps and one gamma: two configurations in total. The membership
# signal rises monotonically with t here (56% at t=100, 63% at 200, 69% at
# 300 for the loss attack), so the grid sits high rather than at the
# small-t values used for the DDPM datasets.
T_GRID=${T_GRID:-"300 400"}
GAMMA_GRID=${GAMMA_GRID:-"0.4"}
# 8 fits in 24 GB at 256x256; the early 256-channel blocks need roughly
# 3 GB per activation tensor, so larger batches OOM on smaller cards.
EVAL_BATCH=${EVAL_BATCH:-8}

# --------------------------------------------------------------- outputs
SPLIT_FULL=${SPLIT_FULL:-data/v2_selfsplit_n${N_PER_CLASS}.pt}
SPLIT=${SPLIT:-data/v2_sub${N_PER_SIDE}.pt}
FT_DIR=${FT_DIR:-models/ft${N_PER_SIDE}_lr${LR}}
OUT=${OUT:-results/imagenet_selfsplit}
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT" data models

# Stage control. The stock control and the fine-tune are independent, so on
# a multi-GPU machine run them concurrently rather than in sequence --
# that is most of the wall clock:
#   CUDA_VISIBLE_DEVICES=0 STAGES=stock            bash run_imagenet_selfsplit.sh
#   CUDA_VISIBLE_DEVICES=1 STAGES=split,ft,attack  bash run_imagenet_selfsplit.sh
# Within an attack stage DIME and the baselines are also independent:
#   RUN_BASELINES=0  runs DIME only;  RUN_DIME=0  runs the baselines only.
STAGES=${STAGES:-split,stock,ft,attack}
RUN_DIME=${RUN_DIME:-1}
RUN_BASELINES=${RUN_BASELINES:-1}
METHODS=${METHODS:-sima}       # see evaluate_imagenet.py --methods
has () { [[ ",$STAGES," == *",$1,"* ]]; }

echo "checkpoint   : $CKPT"
echo "split        : $SPLIT  (from $SPLIT_FULL)"
echo "fine-tune dir: $FT_DIR"
echo "stages       : $STAGES"
echo

# ------------------------------------------------- 1. build the self-split
if has split; then
  echo "########## 1/4  self-split ##########"
  if [[ ! -f "$SPLIT_FULL" ]]; then
    python build_v2_selfsplit.py --v2_root "$V2_ROOT" \
        --n_per_class "$N_PER_CLASS" --out "$SPLIT_FULL"
  else
    echo "using existing $SPLIT_FULL"
  fi
  if [[ ! -f "$SPLIT" ]]; then
    python subset_split.py --in "$SPLIT_FULL" \
        --n_per_side "$N_PER_SIDE" --out "$SPLIT"
  else
    echo "using existing $SPLIT"
  fi
  echo
fi

[[ -f "$SPLIT" ]] || { echo "ERROR: $SPLIT missing -- run the split stage first"; exit 1; }

# -------------------------------------- 2. stock checkpoint = the control
if has stock; then
  echo "########## 2/4  STOCK checkpoint (negative control) ##########"
  echo "Expected: chance on every arm. The model trained on neither half."
  if [[ "$RUN_DIME" == 1 ]]; then
    python evaluate_dime_imagenet_control.py \
        --checkpoint "$CKPT" --split_file "$SPLIT" \
        --q_ref_grid "$Q_REF" --seeds 0 \
        --t_grid $T_GRID --gamma_grid $GAMMA_GRID \
        --batch_size "$EVAL_BATCH" \
        --out "$OUT/dime_stock_${STAMP}.json" \
        2>&1 | tee "$OUT/dime_stock_${STAMP}.txt"
  fi
  if [[ "$RUN_BASELINES" == 1 ]]; then
    python evaluate_imagenet.py \
        --checkpoint "$CKPT" --split_file "$SPLIT" \
        --methods "$METHODS" --batch_size "$EVAL_BATCH" \
        2>&1 | tee "$OUT/baselines_stock_${STAMP}.txt"
  fi
  echo
fi

# ------------------------------------------------ 3. fine-tune on side A
if has ft; then
  echo "########## 3/4  fine-tune on side A ##########"
  [[ -n "$GD_REPO" ]] || { echo "ERROR: set GD_REPO to a guided-diffusion checkout"; exit 1; }
  python finetune_adm_v2.py \
      --split_file "$SPLIT" --checkpoint "$CKPT" --out_dir "$FT_DIR" \
      --gd_repo "$GD_REPO" \
      --epochs "$EPOCHS" --batch_size "$BATCH" --microbatch "$MICROBATCH" \
      --lr "$LR" --ema_rate 0.99 \
      --save_interval "$SAVE_EVERY" --log_interval 25 \
      2>&1 | tee "$OUT/finetune_${STAMP}.txt"
  echo
fi

# ------------------------------- 4. fine-tuned checkpoint = the treatment
if has attack; then
  FT=$(printf '%s/model_%06d.pt' "$FT_DIR" "$ATTACK_STEP")
  [[ -f "$FT" ]] || {
    echo "ERROR: $FT missing. Checkpoints present:"; ls -1 "$FT_DIR"/model_*.pt 2>/dev/null || echo "  (none)"
    echo "Set ATTACK_STEP to one of the above. The raw model_*.pt weights are"
    echo "the attack target, not the ema_* copies -- see finetune_adm_v2.py."
    exit 1; }
  echo "########## 4/4  FINE-TUNED checkpoint ##########"
  echo "Members are the side-A images fine-tuned on. Attacking $FT"
  if [[ "$RUN_DIME" == 1 ]]; then
    python evaluate_dime_imagenet_control.py \
        --checkpoint "$FT" --split_file "$SPLIT" \
        --q_ref_grid "$Q_REF" --seeds 0 \
        --t_grid $T_GRID --gamma_grid $GAMMA_GRID \
        --batch_size "$EVAL_BATCH" \
        --out "$OUT/dime_finetuned_${STAMP}.json" \
        2>&1 | tee "$OUT/dime_finetuned_${STAMP}.txt"
  fi
  if [[ "$RUN_BASELINES" == 1 ]]; then
    python evaluate_imagenet.py \
        --checkpoint "$FT" --split_file "$SPLIT" \
        --methods "$METHODS" --batch_size "$EVAL_BATCH" \
        2>&1 | tee "$OUT/baselines_finetuned_${STAMP}.txt"
  fi
  echo
fi

cat <<'EOF'
================================================================
Done. The comparison is the 2x2:

                     stock            fine-tuned
  DIME        dime_stock_*.txt    dime_finetuned_*.txt
  baselines   baselines_stock_*   baselines_finetuned_*

Read it honestly. One image per class with class conditioning is an easy
memorisation regime, so the fine-tuned column is an upper bound on what a
realistically trained model leaks. At 250 images per side the evaluation
half holds 125 per side, giving a null SD of AUC of 3.66pp; TPR@1%FPR has
0.8% granularity there and should not be quoted as precise.
================================================================
EOF
