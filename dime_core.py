"""
Core math for DIME (Denoiser Ideal Membership Error) -- architecture-
agnostic. Implements exactly the theory derived in the writeup:

  Level:      hat_L(q) = (1/q) sum_k ||eps*(g0 + gamma*sigma_t*z_k, t)||
  Divergence: hat_D(q) = (1/q) sum_k z_k^T (eps_k - eps_base) / (gamma*sigma_t)

Both use the SAME q perturbed draws z_k (Rademacher probes: z_i in {-1,+1},
chosen over Gaussian for provably lower Hutchinson-estimator variance --
Var(z^T J z) excludes the diagonal-squared term under Rademacher probing.
Satisfies the same E[z]=0, Cov(z)=I_d required by the derivation, so the
theory is unaffected). Total query cost per image, per (t, gamma): q + 1
(q perturbed, shared between level and divergence, + 1 shared base query
at g0).

`query_fn(g_batch, aux_batch)` is a closure that already knows its timestep
t internally; `aux_batch` is an OPTIONAL auxiliary tensor (e.g. class labels
for the conditional pipeline) sliced identically and explicitly alongside
g_batch at every sub-batching point -- avoids any implicit/stateful
position-tracking between calls, which is a known source of subtle,
silent bugs (see: this project's SimA-MC label-repeat incident).

NOTE ON THE M-WEIGHT CONSTANT: the theory-fixed weighting used in
`grid_search_level_divergence`'s M selection and in `apply_M` is
weight = sigma_t**3, NOT sigma_t**3/sqrt_abar_t. The latter was an earlier,
numerically-disproven version -- verified via a direct finite-difference
comparison against the exact closed-form Jacobian, which confirmed
tr(J) = d/sigma_t - (1/sigma_t**3)*tr(C), with no sqrt_abar_t factor. If
you are diffing this file against an older copy that still has
sigma_t**3/sqrt_abar_t, that older copy has an unresolved bug.
"""
import numpy as np
import torch


def compute_base_query(query_fn, x0_batch, sqrt_abar_t, device, physical_batch_size, aux_batch=None):
    """Computes eps_base = eps*(g0, t) once -- depends only on t (via
    sqrt_abar_t and query_fn), NOT on gamma. Callers sweeping multiple gamma
    values at fixed t should call this ONCE and reuse the result."""
    b = x0_batch.shape[0]
    g0 = sqrt_abar_t * x0_batch
    chunks = []
    for start in range(0, b, physical_batch_size):
        end = start + physical_batch_size
        aux_slice = aux_batch[start:end].to(device) if aux_batch is not None else None
        chunks.append(query_fn(g0[start:end].to(device), aux_slice))
    return torch.cat(chunks, dim=0)


def compute_level_divergence_batch(query_fn, x0_batch, sqrt_abar_t, sigma_t, gamma, q,
                                     device, physical_batch_size, aux_batch=None,
                                     eps_base_precomputed=None):
    """
    x0_batch: (b, C, H, W) CPU tensor.
    aux_batch: optional (b, ...) CPU tensor (e.g. class labels), sliced
        identically to x0_batch/g at every call -- pass None if unused.
    eps_base_precomputed: optional, pass in a base query already computed via
        compute_base_query() to avoid recomputing it (base only depends on t,
        not gamma -- callers sweeping gamma at fixed t should precompute once).
    query_fn(g_batch, aux_slice) -> eps_batch.
    Returns: hat_L, hat_D, each shape (b,) numpy arrays.
    """
    b = x0_batch.shape[0]
    g0 = sqrt_abar_t * x0_batch

    def sliced_query(g_full, start, end):
        aux_slice = aux_batch[start:end].to(device) if aux_batch is not None else None
        return query_fn(g_full[start:end].to(device), aux_slice)

    if eps_base_precomputed is not None:
        eps_base = eps_base_precomputed
    else:
        eps_base_chunks = []
        for start in range(0, b, physical_batch_size):
            end = start + physical_batch_size
            eps_base_chunks.append(sliced_query(g0, start, end))
        eps_base = torch.cat(eps_base_chunks, dim=0)

    # --- q perturbed queries, shared between level and divergence ---
    # Rademacher probes (z_i in {-1,+1}) instead of Gaussian: satisfies the
    # same E[z]=0, Cov(z)=I_d required by the Hutchinson identity (so the
    # derivation is unaffected), but provably reduces estimator variance --
    # Var(z^T J z) for Rademacher excludes the diagonal-squared term present
    # in the Gaussian case (Hutchinson 1989; Avron & Toledo 2011).
    level_sum = torch.zeros(b, device=device)
    div_sum = torch.zeros(b, device=device)
    for k in range(q):
        z_k = (torch.randint(0, 2, g0.shape, dtype=torch.float32) * 2 - 1)  # Rademacher, CPU
        g_k = g0 + gamma * sigma_t * z_k
        eps_k_chunks = []
        for start in range(0, b, physical_batch_size):
            end = start + physical_batch_size
            eps_k_chunks.append(sliced_query(g_k, start, end))
        eps_k = torch.cat(eps_k_chunks, dim=0)

        z_k_dev = z_k.to(device)
        level_sum += eps_k.flatten(1).norm(dim=1)
        div_sum += (z_k_dev.flatten(1) * (eps_k - eps_base).flatten(1)).sum(dim=1) / (gamma * sigma_t)

    hat_L = (level_sum / q).cpu().numpy()
    hat_D = (div_sum / q).cpu().numpy()
    return hat_L, hat_D


def standardize(values, mean=None, std=None):
    if mean is None:
        mean, std = values.mean(), values.std() + 1e-8
    return (values - mean) / std, mean, std


def grid_search_level_divergence(query_fn_factory, x0_calib, sqrt_abar_t_fn, sigma_t_fn,
                                   t_grid, gamma_grid, q, labels_calib, device,
                                   physical_batch_size, n_angles=16, aux_calib=None):
    """
    Computes (hat_L, hat_D) for EVERY (t, gamma) cell once, caching results,
    then does THREE independent post-hoc selections from the same cache:
      - best_level: (t, gamma) maximizing Level (L^2) alone's calibration AUC
      - best_combined: (t, gamma, theta) maximizing the free-theta combined score
      - best_M: (t, gamma) maximizing the theory-fixed estimation-error
        statistic M = sigma_t^2 * L^2 - sigma_t^3 * D, per the
        bias-variance decomposition -- no theta search, weighting fixed by
        theory rather than fit to calibration data.
    No duplicate network queries between the three -- all read the same cache.
    Returns (best_level, best_combined, best_M), each a dict.
    """
    from sklearn.metrics import roc_auc_score
    cache = {}  # (t, gamma) -> (hat_L, hat_D, sqrt_abar_t, sigma_t)
    for t in t_grid:
        query_fn = query_fn_factory(t)
        sqrt_abar_t, sigma_t = sqrt_abar_t_fn(t), sigma_t_fn(t)

        # Base query computed ONCE for this t, reused across every gamma below
        eps_base_full = compute_base_query(query_fn, x0_calib, sqrt_abar_t, device,
                                             physical_batch_size, aux_batch=aux_calib)
        for gamma in gamma_grid:
            hat_L, hat_D = compute_level_divergence_batch(
                query_fn, x0_calib, sqrt_abar_t, sigma_t, gamma, q, device,
                physical_batch_size, aux_batch=aux_calib, eps_base_precomputed=eps_base_full)
            cache[(t, gamma)] = (hat_L, hat_D, sqrt_abar_t, sigma_t)

    # --- Selection 1: Level alone (uses L^2, per the bias-variance decomposition) ---
    # Sign is FIXED by theory (lower response magnitude near x* => more likely
    # member), NOT chosen by comparing calibration AUC vs 1-AUC. That
    # comparison is a noisy binary decision at small n_calib -- confirmed to
    # cause catastrophic sign flips (AUC ~0.30 instead of ~0.70) on tiny
    # (n=25) calibration sets; removing it costs nothing at large n_calib,
    # where the "correct" direction was already being selected reliably.
    best_level = {"auc": -1, "t": None, "gamma": None, "mean": None, "std": None}
    for (t, gamma), (hat_L, hat_D, sqrt_abar_t, sigma_t) in cache.items():
        hat_L2 = hat_L ** 2
        L2_std, mean_l2, std_l2 = standardize(hat_L2)
        score = -L2_std  # fixed sign: lower L^2 => higher (more member-like) score
        auc = roc_auc_score(labels_calib, score)
        if auc > best_level["auc"]:
            best_level = {"auc": auc, "t": t, "gamma": gamma, "mean": mean_l2, "std": std_l2,
                           "sign": -1.0}

    # --- Selection 2: Combined (free-theta, L^2 + divergence) ---
    best_combined = {"auc": -1, "t": None, "gamma": None, "theta": None, "stats": None}
    for (t, gamma), (hat_L, hat_D, sqrt_abar_t, sigma_t) in cache.items():
        hat_L2 = hat_L ** 2
        L2_std, mean_l2, std_l2 = standardize(hat_L2)
        D_std, mean_d, std_d = standardize(hat_D)
        for theta in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
            score = np.cos(theta) * L2_std + np.sin(theta) * D_std
            auc = roc_auc_score(labels_calib, score)
            if auc > best_combined["auc"]:
                best_combined = {"auc": auc, "t": t, "gamma": gamma, "theta": theta,
                                  "stats": (mean_l2, std_l2, mean_d, std_d)}

    # --- Selection 3: M (theory-fixed weighting, no theta search) ---
    # CORRECTED: weight = sigma_t**3 (no sqrt_abar_t division -- see module
    # docstring for the numerical verification of this correction).
    best_M = {"auc": -1, "t": None, "gamma": None, "mean": None, "std": None}
    for (t, gamma), (hat_L, hat_D, sqrt_abar_t, sigma_t) in cache.items():
        weight = sigma_t ** 3  # CORRECTED: was (sigma_t**3)/sqrt_abar_t
        hat_M = (sigma_t ** 2) * (hat_L ** 2) - weight * hat_D
        M_std, mean_m, std_m = standardize(hat_M)
        auc_raw = roc_auc_score(labels_calib, M_std)
        auc = max(auc_raw, 1 - auc_raw)
        if auc > best_M["auc"]:
            best_M = {"auc": auc, "t": t, "gamma": gamma, "mean": mean_m, "std": std_m,
                      "sign": 1.0 if auc_raw >= 1 - auc_raw else -1.0}

    return best_level, best_combined, best_M


def apply_level_only(query_fn, x0_eval, sqrt_abar_t, sigma_t, gamma, q, mean, std, sign,
                       device, physical_batch_size, aux_eval=None):
    hat_L, _ = compute_level_divergence_batch(
        query_fn, x0_eval, sqrt_abar_t, sigma_t, gamma, q, device,
        physical_batch_size, aux_batch=aux_eval)
    hat_L2 = hat_L ** 2  # bias-variance decomposition uses L^2, not raw L
    L2_std = sign * (hat_L2 - mean) / std
    return L2_std, hat_L


def apply_level_divergence(query_fn, x0_eval, sqrt_abar_t, sigma_t, gamma, q, theta, stats,
                             device, physical_batch_size, aux_eval=None):
    mean_l2, std_l2, mean_d, std_d = stats
    hat_L, hat_D = compute_level_divergence_batch(
        query_fn, x0_eval, sqrt_abar_t, sigma_t, gamma, q, device,
        physical_batch_size, aux_batch=aux_eval)
    hat_L2 = hat_L ** 2
    L2_std = (hat_L2 - mean_l2) / std_l2
    D_std = (hat_D - mean_d) / std_d
    return np.cos(theta) * L2_std + np.sin(theta) * D_std, hat_L, hat_D


def apply_M(query_fn, x0_eval, sqrt_abar_t, sigma_t, gamma, q, mean, std, sign,
            device, physical_batch_size, aux_eval=None):
    hat_L, hat_D = compute_level_divergence_batch(
        query_fn, x0_eval, sqrt_abar_t, sigma_t, gamma, q, device,
        physical_batch_size, aux_batch=aux_eval)
    weight = sigma_t ** 3  # CORRECTED: was (sigma_t**3)/sqrt_abar_t
    hat_M = (sigma_t ** 2) * (hat_L ** 2) - weight * hat_D
    M_std = sign * (hat_M - mean) / std
    return M_std, hat_M


# =====================================================================
# ABLATION SUPPORT (added for the USENIX Sec '27 Cycle 1 response).
#
# Everything below is a PURE ADDITION -- no function above this line is
# modified, so `grid_search_level_divergence` / `apply_level_only` /
# `apply_level_divergence` / `apply_M` reproduce the submitted numbers
# exactly. The ablation reuses the same query primitives
# (`compute_base_query`, `compute_level_divergence_batch`) so that every
# arm is scored from IDENTICAL queries at identical cost (q+1 per image
# per (t, gamma) cell).
#
# The reviewers' ablation asks (A core issue 1, C's sole objection,
# D's A1) reduce to restricting theta in the combined score
#     s(theta) = cos(theta) * L2_std + sin(theta) * D_std
# Because the submitted sign convention for the level arm is -L2_std
# (lower L^2 => more member-like), the pure arms sit at:
#     theta = pi       -> bias-only      (-L2_std)
#     theta = 3*pi/2   -> crowding-only  (-D_std, sign matching the
#                         -sigma_t^3 * D term of the M decomposition)
# With n_angles a multiple of 4, both land exactly on the search grid,
# so the pure arms are NESTED inside the combined search. Consequently
# combined CALIBRATION AUC >= bias-only calibration AUC by construction;
# only the held-out eval comparison is meaningful, and the
# calibration-to-eval gap per arm is the evidence on overfitting.
# =====================================================================


def tpr_at_fpr(labels, scores, target_fpr=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = fpr <= target_fpr
    return float(tpr[mask].max()) if np.any(mask) else 0.0


def best_balanced_accuracy(labels, scores):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    return float(((tpr * n_pos + (1 - fpr) * n_neg) / len(labels)).max())


def threshold_at_fpr(labels, scores, target_fpr=0.01):
    """Score threshold achieving the highest TPR subject to FPR <= target."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(labels, scores)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return float(np.inf)
    return float(thr[idx[np.argmax(tpr[idx])]])


def all_metrics(labels, scores):
    from sklearn.metrics import roc_auc_score
    return (float(roc_auc_score(labels, scores)),
            best_balanced_accuracy(labels, scores),
            tpr_at_fpr(labels, scores, 0.01))


def bootstrap_tpr_ci(labels, scores, n_boot=1000, target_fpr=0.01,
                     alpha=0.05, seed=0):
    """
    Percentile bootstrap CI for TPR@target_fpr, resampling evaluation
    images with replacement. Addresses Reviewer A's request for
    variability on the tail metric (visibly unstable in several cells).
    Members and non-members are resampled SEPARATELY so each bootstrap
    replicate keeps the original class balance -- otherwise the FPR grid
    itself jitters and widens the interval for the wrong reason.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        take = np.concatenate([rng.choice(pos_idx, size=len(pos_idx), replace=True),
                               rng.choice(neg_idx, size=len(neg_idx), replace=True)])
        stats[b] = tpr_at_fpr(labels[take], scores[take], target_fpr)
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def build_cache(query_fn_factory, x0_batch, sqrt_abar_t_fn, sigma_t_fn,
                t_grid, gamma_grid, q, device, physical_batch_size,
                aux_batch=None):
    """
    Computes (hat_L, hat_D) for every (t, gamma) cell, exactly as
    `grid_search_level_divergence` does internally, but RETURNS the cache
    so that every ablation arm can be selected and scored from the same
    queries with no re-querying. The base query is computed once per t and
    reused across gamma (it does not depend on gamma).

    Returns: dict (t, gamma) -> (hat_L, hat_D, sqrt_abar_t, sigma_t)
    """
    cache = {}
    for t in t_grid:
        query_fn = query_fn_factory(t)
        sqrt_abar_t, sigma_t = sqrt_abar_t_fn(t), sigma_t_fn(t)
        eps_base_full = compute_base_query(query_fn, x0_batch, sqrt_abar_t, device,
                                           physical_batch_size, aux_batch=aux_batch)
        for gamma in gamma_grid:
            hat_L, hat_D = compute_level_divergence_batch(
                query_fn, x0_batch, sqrt_abar_t, sigma_t, gamma, q, device,
                physical_batch_size, aux_batch=aux_batch,
                eps_base_precomputed=eps_base_full)
            cache[(t, gamma)] = (hat_L, hat_D, sqrt_abar_t, sigma_t)
    return cache


def _cell_standardized(hat_L, hat_D):
    """L^2 and D, each standardized; returns arrays plus the calibration
    constants needed to apply the same transform at eval time."""
    L2_std, mean_l2, std_l2 = standardize(hat_L ** 2)
    D_std, mean_d, std_d = standardize(hat_D)
    return L2_std, D_std, (mean_l2, std_l2, mean_d, std_d)


BIAS_ONLY_THETA = np.pi
CROWD_ONLY_THETA = 1.5 * np.pi


def select_arms_from_cache(cache, labels_calib, n_angles=16,
                           hat_D_override=None):
    """
    Runs every ablation arm's hyperparameter selection against one shared
    calibration cache. No network queries happen here.

    hat_D_override: optional dict (t, gamma) -> permuted hat_D, used by the
        full-shuffle placebo control (see `shuffle_cache_D`). When supplied,
        selection sees a crowding vector whose per-image correspondence has
        been destroyed but whose marginal distribution and the size of the
        search grid are unchanged.

    Arms returned (each a dict with auc/t/gamma/stats as applicable):
        bias_only   -- theta = pi      (-L2_std), the submitted Level arm
        crowd_only  -- theta = 3*pi/2  (-D_std)
        combined    -- free theta over n_angles
        M           -- theory-fixed weighting, no theta search

    Also returned per arm: 'n_configs', the number of calibration
    configurations that arm searched. Reviewer A's "additional
    hyperparameter flexibility" concern is answered by reporting these
    alongside the shuffle control, not by the arm table alone.
    """
    from sklearn.metrics import roc_auc_score
    if n_angles % 4 != 0:
        raise ValueError(
            f"n_angles={n_angles} is not a multiple of 4, so theta=pi and "
            "theta=3*pi/2 do not land on the search grid and the pure arms "
            "are no longer nested inside the combined search.")

    n_cells = len(cache)
    theta_grid = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)

    bias_only = {"auc": -1, "n_configs": n_cells}
    crowd_only = {"auc": -1, "n_configs": 2 * n_cells}
    combined = {"auc": -1, "n_configs": n_cells * n_angles}
    M_arm = {"auc": -1, "n_configs": n_cells}
    # Diagnostic only: what the OPPOSITE crowding sign would have scored.
    # Reported, never selected on -- picking the sign by calibration AUC is
    # exactly the noisy binary decision that caused the earlier sign-flip
    # failure at small n_calib.
    crowd_flipped_best = -1.0

    for (t, gamma), (hat_L, hat_D, sqrt_abar_t, sigma_t) in cache.items():
        if hat_D_override is not None:
            hat_D = hat_D_override[(t, gamma)]
        L2_std, D_std, stats = _cell_standardized(hat_L, hat_D)
        mean_l2, std_l2, mean_d, std_d = stats

        # --- bias-only (theta = pi) ---
        auc = roc_auc_score(labels_calib, -L2_std)
        if auc > bias_only["auc"]:
            bias_only = {"auc": auc, "t": t, "gamma": gamma, "theta": BIAS_ONLY_THETA,
                         "stats": stats, "n_configs": n_cells}

        # --- crowding-only: BOTH pure-crowding signs are searched ---
        # The earlier version fixed the sign to -D_std by analogy with the
        # -sigma_t^3 * D term of the M decomposition. The reliability
        # diagnostic showed that was wrong: the sign of D's association
        # with membership FLIPS with (t, gamma) on real checkpoints -- at
        # small gamma members have lower D, at large gamma higher -- so a
        # fixed sign made the crowding arm look like chance (~49.5% AUC)
        # when the better sign reaches ~59% on CIFAR-10. Searching both
        # signs here mirrors what the combined arm already does (its grid
        # contains pi/2 and 3*pi/2), so the arms are now comparable.
        # n_configs counts both signs, keeping the budget accounting honest.
        for sgn, th in ((+1.0, 0.5 * np.pi), (-1.0, CROWD_ONLY_THETA)):
            auc = roc_auc_score(labels_calib, sgn * D_std)
            if auc > crowd_only["auc"]:
                crowd_only = {"auc": auc, "t": t, "gamma": gamma, "theta": th,
                              "crowd_sign": sgn, "stats": stats,
                              "n_configs": 2 * n_cells}
        crowd_flipped_best = max(crowd_flipped_best,
                                 roc_auc_score(labels_calib, D_std),
                                 roc_auc_score(labels_calib, -D_std))

        # --- combined (free theta) ---
        for theta in theta_grid:
            score = np.cos(theta) * L2_std + np.sin(theta) * D_std
            auc = roc_auc_score(labels_calib, score)
            if auc > combined["auc"]:
                combined = {"auc": auc, "t": t, "gamma": gamma, "theta": float(theta),
                            "stats": stats, "n_configs": n_cells * n_angles}

        # --- M (theory-fixed weighting) ---
        hat_M = (sigma_t ** 2) * (hat_L ** 2) - (sigma_t ** 3) * hat_D
        M_std, mean_m, std_m = standardize(hat_M)
        auc_raw = roc_auc_score(labels_calib, M_std)
        auc = max(auc_raw, 1 - auc_raw)
        if auc > M_arm["auc"]:
            M_arm = {"auc": auc, "t": t, "gamma": gamma, "mean": mean_m, "std": std_m,
                     "sign": 1.0 if auc_raw >= 1 - auc_raw else -1.0,
                     "n_configs": n_cells}

    crowd_only["auc_opposite_sign_diagnostic"] = float(crowd_flipped_best)
    return {"bias_only": bias_only, "crowd_only": crowd_only,
            "combined": combined, "M": M_arm}


def score_theta_arm(hat_L_eval, hat_D_eval, theta, stats):
    """Applies a calibrated (theta, standardization) to eval-set statistics.
    Standardization constants come from CALIBRATION, never refit on eval."""
    mean_l2, std_l2, mean_d, std_d = stats
    L2_std = (hat_L_eval ** 2 - mean_l2) / std_l2
    D_std = (hat_D_eval - mean_d) / std_d
    return np.cos(theta) * L2_std + np.sin(theta) * D_std


def score_M_arm(hat_L_eval, hat_D_eval, sigma_t, mean, std, sign):
    hat_M = (sigma_t ** 2) * (hat_L_eval ** 2) - (sigma_t ** 3) * hat_D_eval
    return sign * (hat_M - mean) / std


def shuffle_cache_D(cache, seed=0):
    """
    Placebo control. Returns a dict (t, gamma) -> hat_D permuted across
    images, leaving hat_L, the marginal distribution of hat_D, the grid
    size, and the query cost untouched. The SAME permutation is applied in
    every cell, so cross-cell structure is preserved and only the
    image-to-crowding-value correspondence is destroyed.

    Two controls are built from this:
      eval-shuffle -- calibrate normally, permute hat_D at eval only.
                      Tests whether per-image crowding information is what
                      the calibrated combination is actually using.
      full-shuffle -- permute in calibration AND eval, re-selecting
                      (t, gamma, theta) on the permuted signal. This is the
                      control that answers Reviewer A's "additional
                      hyperparameter flexibility": the combined arm keeps
                      its full n_cells * n_angles search budget while the
                      crowding signal carries no information, so any
                      remaining advantage over bias-only is attributable to
                      grid size rather than to crowding.
    """
    rng = np.random.default_rng(seed)
    any_D = next(iter(cache.values()))[1]
    perm = rng.permutation(len(any_D))
    return {cell: vals[1][perm] for cell, vals in cache.items()}


def flip_table(labels, bias_scores, comb_scores, target_fpr=0.01):
    """
    Reviewer C asked, verbatim, how often "a candidate image looks
    member-like under the bias term but then is correctly rejected once
    crowding is considered". This cross-tabulates the two arms' decisions
    at their respective 1% FPR operating points.

    Call it with both arms scored at the SAME (t, gamma) cell so that
    theta is the only difference between them -- otherwise the table
    conflates the crowding term with a hyperparameter change.
    """
    labels = np.asarray(labels)
    b_thr = threshold_at_fpr(labels, bias_scores, target_fpr)
    c_thr = threshold_at_fpr(labels, comb_scores, target_fpr)
    b_flag = np.asarray(bias_scores) >= b_thr
    c_flag = np.asarray(comb_scores) >= c_thr
    mem, non = labels == 1, labels == 0
    return {
        "n_members": int(mem.sum()),
        "n_nonmembers": int(non.sum()),
        # the cell Reviewer C asked about:
        "nonmember_rescued_by_crowding": int((non & b_flag & ~c_flag).sum()),
        "member_recovered_by_crowding": int((mem & ~b_flag & c_flag).sum()),
        # costs, reported for symmetry -- crowding is not free
        "member_lost_to_crowding": int((mem & b_flag & ~c_flag).sum()),
        "nonmember_introduced_by_crowding": int((non & ~b_flag & c_flag).sum()),
        "agree_flag": int((b_flag & c_flag).sum()),
        "agree_reject": int((~b_flag & ~c_flag).sum()),
        "bias_threshold": b_thr,
        "combined_threshold": c_thr,
    }


# =====================================================================
# TRANSFER / CROSS-DATASET SUPPORT (USENIX Sec '27 Cycle 1 response,
# Reviewer B Q1: "how can DIME work when an auditor may not have a clean
# dataset that matches the training distribution of the target model?").
#
# Again a pure addition. Note that evaluate_dime_ablation.py carries its
# own local LazyEvalCache; the aux-aware version below is a superset, kept
# separate so that an ablation job already in flight is untouched.
# =====================================================================


def score_all_configs(cache, labels_calib, n_angles=16):
    """
    Calibration AUC of EVERY (t, gamma, theta) configuration, not just the
    best. Needed to pick a single fixed default setting shared across
    datasets: the default is chosen to maximize mean calibration AUC over
    the SOURCE datasets only (leave-one-out), never using the target's own
    labels.

    Returns: dict (t, gamma, theta) -> calibration AUC
    """
    from sklearn.metrics import roc_auc_score
    out = {}
    theta_grid = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    for (t, gamma), (hat_L, hat_D, _, _) in cache.items():
        L2_std, D_std, _ = _cell_standardized(hat_L, hat_D)
        for theta in theta_grid:
            score = np.cos(theta) * L2_std + np.sin(theta) * D_std
            out[(t, gamma, float(theta))] = float(roc_auc_score(labels_calib, score))
    return out


def standardize_unlabeled(hat_L_eval, hat_D_eval):
    """
    Standardization constants fitted on the TARGET's own evaluation pool
    without using labels. This is the transfer protocol's key move: an
    auditor always has the unlabeled candidate set, so only
    (t, gamma, theta) need to come from elsewhere. Returns the same
    4-tuple shape that score_theta_arm expects.
    """
    _, mean_l2, std_l2 = standardize(hat_L_eval ** 2)
    _, mean_d, std_d = standardize(hat_D_eval)
    return (mean_l2, std_l2, mean_d, std_d)


class LazyEvalCacheAux:
    """
    Eval-set (hat_L, hat_D) per (t, gamma) cell, computed on first request
    and memoized. Accepts an optional aux tensor (class labels for the
    conditional pipeline), sliced alongside the image batch by
    compute_level_divergence_batch.

    Only cells some arm actually selects are queried, which matters here
    because the transfer matrix needs each target evaluated at every
    source's chosen cell.
    """

    def __init__(self, query_fn_factory, x0_eval, sqrt_abar_t_fn, sigma_t_fn,
                 q, device, physical_batch_size, aux_eval=None):
        self.query_fn_factory = query_fn_factory
        self.x0_eval = x0_eval
        self.sqrt_abar_t_fn = sqrt_abar_t_fn
        self.sigma_t_fn = sigma_t_fn
        self.q = q
        self.device = device
        self.pbs = physical_batch_size
        self.aux_eval = aux_eval
        self._cache = {}
        self.n_cells_queried = 0

    def get(self, t, gamma):
        key = (t, gamma)
        if key not in self._cache:
            query_fn = self.query_fn_factory(t)
            sqrt_abar_t, sigma_t = self.sqrt_abar_t_fn(t), self.sigma_t_fn(t)
            hat_L, hat_D = compute_level_divergence_batch(
                query_fn, self.x0_eval, sqrt_abar_t, sigma_t, gamma, self.q,
                self.device, self.pbs, aux_batch=self.aux_eval)
            self._cache[key] = (hat_L, hat_D, sqrt_abar_t, sigma_t)
            self.n_cells_queried += 1
        return self._cache[key]
