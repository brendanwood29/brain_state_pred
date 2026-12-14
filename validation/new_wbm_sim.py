import math
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat

# REMOVED: unused imports (matplotlib, pandas, winsorize)
# REMOVED for performance: torch / GPU. The BOLD convolution now uses
#   scipy.signal.oaconvolve (this is the use for the previously unused `signal` import)
#   in float64 on CPU, and the perturbation readout is a single dot product.

# ----------------------------------------------------------------------------
# Model parameters
# ----------------------------------------------------------------------------
w = 0.55  # self-excitation scaling factor
G = 3.5  # long-range scaling factor
JN = 0.2609  # overall excitatory strength
I0 = 0.3255  # mean of background input
tau0 = 0.002  # noise time constant
sigma = 0.005  # noise amplitude
tauS = 0.1  # synaptic time constant
gamma = 0.641  # saturation factor for gating variable
dt = 0.002  # CHANGED: comment was "dt of Newton's method"; it is the Euler step.
# NOTE (not changed): dt == tau0 is only safe because the OU update below is now exact.
# The old Euler OU update was degenerate at dt/tau0 = 1.

# CHANGED: exact Ornstein-Uhlenbeck update constants (new).
#   Old update: Ib = Ib + (dt/tau0) * (-(Ib - I0) + sqrt(tau0) * sigma * Ib_in[idx])
#   With dt/tau0 = 1 that made Ib = I0 + 0.0447*sigma*noise, i.e. white noise with
#   std ~0.0002 (about 22x too weak, no temporal correlation).
#   The exact update gives the correct stationary std of sigma/sqrt(2) ~ 0.0035.
OU_DECAY = np.exp(-dt / tau0)
OU_SD = sigma * np.sqrt((1.0 - OU_DECAY**2) / 2.0)

# ----------------------------------------------------------------------------
# Simulation settings
# ----------------------------------------------------------------------------
# CHANGED: these were hard-coded inside main(); moved here so they are visible.
TR = 0.72
N_TR = 1200  # number of TRs kept (same as before: int(TR * 1200) = 864 s)
N_SEEDS = 50
BURN_IN_S = (
    60.0  # ADDED: burn-in (seconds) discarded from saved BOLD. Old value: none (0 s).
)

PERT_T = 5.0  # seconds simulated per perturbation run (unchanged: was 5)
PERT_DUR = 0.1  # seconds the perturbation lasts (unchanged: was 0.1)
# CHANGED: perturbation is now an input *current* added to I (explicit units).
#   Old: 5.0 added to Ib_in (noise units). At the original settings that is
#   5 * sqrt(tau0) * sigma = 0.001118 in current, so I kept the same effective size.
PERT_DI = 0.001118
# CHANGED: readout defined in seconds instead of the hard-coded B_unpert[4].
#   Old: index 4 -> fine index start + 4*step = 1799 -> ~3.6 s (only at TR = 0.72).
#   Now the readout is TR-independent and gives the identical index (1799) at TR = 0.72.
READOUT_T = 3.6
PERT_STEP_TR = (
    100  # CHANGED: spacing of perturbation start points in TRs. Old value: 500.
)
# NOTE: the old pert_start_list was range(2000, B_res.shape[0] - int(pert_T / TR), 500)
#   with B_res.shape[0] = 1200, so it was EMPTY and realEC was divided by 0 (all NaN).
#   Start points now begin right after burn-in.

OUT_DIR = Path("./validation/val_data/WBM_simulation_data/new_sim_data1")

# ADDED: save the perturbed BOLD time series for plotting. Old: only realEC was saved.
SAVE_PERT_TS = True
PERT_TS_DT = 0.05  # seconds between saved samples (must be a multiple of dt)


# CHANGED for performance: the HRF kernel is built once, not rebuilt on every call.
# CHANGED: length uses round(60 / dt) instead of int(60 / dt) (float-safe).
def fbold(t, p=2, taubold=1.25, o=2.25):
    "Boynton gamma function used as a HRF kernel"

    kernel = np.zeros_like(t)
    idx = t >= o
    kernel[idx] = (
        ((t[idx] - o) / taubold) ** (p - 1)
        / math.factorial(p - 1)
        * np.exp(-(t[idx] - o) / taubold)
    )

    return kernel
    # NOTE (not changed): kernel has no 1/taubold normalisation (integrates to 1.25), and the
    # discrete convolution has no "* dt", so BOLD amplitude is ~1/dt (500x) the continuous
    # integral. Harmless for z-scored data / correlations; matters only for absolute scale.


KERNEL = fbold(np.arange(round(60 / dt)) * dt)


# ----------------------------------------------------------------------------
# Structural data
# ----------------------------------------------------------------------------
def _to_str(x):
    # ADDED: loadmat labels are nested numpy arrays; unwrap them to a plain string.
    while isinstance(x, np.ndarray):
        x = x.flat[0]
    return str(x)


# CHANGED: loading + label writing moved from module level into a function, so importing
# this file no longer reads/writes files. Old: ran at import time.
def load_structural_data():
    load_data = loadmat("validation/val_data/WBM_simulation_data/Human_66.mat")
    C = np.array(load_data["C"])
    anat_labels = load_data["anat_lbls"]
    order = np.array(load_data["Order"][0]) - 1
    # CHANGED: clearer, same result. Old: C = (C[order].T)[order].T
    C = C[np.ix_(order, order)]
    anat_labels = anat_labels[order]

    # CHANGED: old code did `f.write(label + "\n")`, which fails/misbehaves on numpy arrays.
    with open("./validation/val_data/WBM_simulation_data/66p_labels.txt", "w") as f:
        for label in anat_labels:
            f.write(_to_str(label) + "\n")

    # REMOVED: `C = C` (no-op)
    # NOTE (not changed): check np.diag(C) == 0 (self-coupling is already handled by `w`),
    # and note that G = 3.5 only means something relative to how C was normalised.
    return C, anat_labels


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def F(I, a=270.0, b=108.0, d=0.154):
    "Transfer function used to determine population-firing rate r with synaptic input I"

    # CHANGED: handles the 0/0 singularity at a*I - b == 0 (limit is 1/d) and uses expm1
    # for accuracy. Old: (a * I - b) / (1.0 - np.exp(-d * (a * I - b)))
    x = a * I - b
    small = np.abs(x) < 1e-9
    safe_x = np.where(small, 1.0, x)
    return np.where(small, 1.0 / d, safe_x / (-np.expm1(-d * safe_x)))


def run_dynamics(
    C, S0, Ib0, noise, dI=None, dI_steps=0, save_start=None, save_step=None
):
    """
    Euler simulation of the neural model for K conditions at once.

    CHANGED for performance: old data_simulation() ran one condition per call. This runs
    K conditions in parallel (state shape (K, N)) sharing the same noise, so the 67
    perturbation runs per start point become one loop instead of 67.

    S0, Ib0 : (K, N) initial states
    noise   : (nt, N) standard-normal noise shared by all K conditions
    dI      : (K, N) extra input current added during steps 1..dI_steps (or None)
    Returns S (nt, K, N) and Ib sampled at save_start::save_step (n_saved, K, N).
    """
    nt = noise.shape[0]
    K, N = S0.shape
    M = (G * JN * C).T  # S @ M == (G*JN*C @ S) applied row-wise to a (K, N) batch

    S = np.empty(
        (nt, K, N)
    )  # CHANGED for performance: r and full IB are no longer stored
    S[0] = S0
    S_prev = S0
    Ib = Ib0.copy()
    Ib_saved = []

    for idx in range(1, nt):
        I = w * JN * S_prev + S_prev @ M + Ib
        # ADDED: perturbation is applied to the input current for steps 1..dI_steps.
        # Old: added 5.0 to Ib_in[:50]; index 0 is never used by the loop, so only
        # 49 steps were actually perturbed. Now exactly dI_steps (= 50) steps.
        if dI is not None and idx <= dI_steps:
            I = I + dI
        r = F(I)
        S_prev = S_prev + dt * (gamma * r * (1.0 - S_prev) - S_prev / tauS)
        S[idx] = S_prev
        # CHANGED: exact OU update (see OU_DECAY / OU_SD above).
        Ib = I0 + (Ib - I0) * OU_DECAY + OU_SD * noise[idx]
        if (
            save_start is not None
            and idx >= save_start
            and (idx - save_start) % save_step == 0
        ):
            Ib_saved.append(Ib.copy())

    return S, np.array(Ib_saved)


def bold_from_S(S_fine):
    "Causal HRF convolution of (nt, N) synaptic activity, zero history before t = 0."
    nt = S_fine.shape[0]
    # CHANGED for performance: FFT-based overlap-add convolution in float64 instead of a
    # per-node direct conv1d in float32 (30,000 taps). Same result: B[i] = sum_m S[i-m]*kernel[m].
    return signal.oaconvolve(S_fine, KERNEL[:, None], axes=0)[:nt]


def main():
    OUT_DIR.mkdir(exist_ok=True)  # ADDED: old code failed if ./sim_data didn't exist
    C, _ = load_structural_data()
    N = C.shape[0]

    # CHANGED: round() instead of int() to avoid floating-point off-by-one
    # (e.g. int(0.72 / 0.002) can give 359).
    step = round(TR / dt)
    start = step - 1

    # ADDED: burn-in. Old: no burn-in (S started at 0 and the first ~60 s of BOLD were transient).
    burn_tr = math.ceil(BURN_IN_S / TR)
    total_tr = N_TR + burn_tr
    nt = (
        total_tr * step
    )  # CHANGED: exact integer. Old: int(T / dt) with T = int(TR * 1200)
    T_label = round(TR * N_TR)  # same value as old T used in the filename (864)

    pert_n = round(PERT_T / dt)  # CHANGED: round(); old: int(pert_T / dt)
    pert_steps = round(PERT_DUR / dt)  # CHANGED: round(); old: int(0.1 / dt)
    ts_dec = round(
        PERT_TS_DT / dt
    )  # ADDED: 25 fine steps = 0.05 s between saved samples
    readout_idx = round(READOUT_T / dt) - 1  # = 1799, same as old start + 4*step
    assert readout_idx < pert_n, "PERT_T too short for the readout time"

    # CHANGED: start points. Old: range(2000, B_res.shape[0] - int(pert_T / TR), 500) (empty).
    # Now: from the end of burn-in to the last start whose 5 s run still fits inside the noise array.
    last_start = (nt - pert_n) // step
    pert_starts = list(range(burn_tr, last_start + 1, PERT_STEP_TR))
    assert len(pert_starts) > 0, "no valid perturbation start points"

    for random_seed in range(N_SEEDS):
        # CHANGED: default_rng instead of np.random.seed (no global state).
        # NOTE: this changes the random stream, so numbers will not match old runs.
        rng = np.random.default_rng(random_seed)
        Ib_in = rng.standard_normal((nt, N))

        # CHANGED: Ib starts from the OU stationary distribution around I0.
        # Old: Ib_start = sigma * Ib_in[0]  (~0, not I0).
        Ib_start = I0 + OU_SD * Ib_in[0]
        S_start = np.zeros(N)
        # REMOVED: unused r_start

        S_fine, Ib_saved = run_dynamics(
            C,
            S_start[None],
            Ib_start[None],
            Ib_in,
            save_start=start,
            save_step=step,
        )
        S_fine = S_fine[:, 0, :]
        S_res = S_fine[start::step]
        Ib_res = Ib_saved[:, 0, :]
        B_fine = bold_from_S(
            S_fine
        )  # CHANGED: keep full-resolution BOLD (was subsampled immediately)
        B_res = B_fine[start::step]

        # ADDED: drop the burn-in TRs from the saved data.
        np.savetxt(
            OUT_DIR
            / f"dynamics_raw_T_{T_label}_TR_{round(1000 * TR)}_seed_{random_seed:03d}.txt",
            B_res[burn_tr:],
        )

        # ------------------------------------------------------------------
        # Ground-truth effective connectivity via perturbation
        # ------------------------------------------------------------------
        # NOTE (not changed): realEC[i, j] = effect of perturbing node i on node j
        # (rows = source, columns = target). Transpose if your estimator uses [target, source].
        realEC = np.zeros((N, N))
        K = N + 1  # condition 0 = unperturbed, conditions 1..N = perturb node i-1
        dI = np.zeros((K, N))
        dI[1:] = PERT_DI * np.eye(N)
        # ADDED: saved time series, one entry per start point
        unpert_list = []  # unperturbed BOLD, float64
        dbold_list = []  # perturbed minus unperturbed BOLD, float32

        for pert_start in pert_starts:
            # CHANGED: noise slice start. Old: start + pert_start * step (one TR too late, so the
            # restored state and the noise belonged to different times).
            # The restored state is at fine index i0 = start + (pert_start - 1) * step.
            i0 = start + (pert_start - 1) * step
            noise = Ib_in[
                i0 : i0 + pert_n
            ]  # CHANGED: pert_n via round(); old int(pert_T / dt)

            S0 = np.tile(S_res[pert_start - 1], (K, 1))
            Ib0 = np.tile(Ib_res[pert_start - 1], (K, 1))

            # CHANGED for performance: 1 batched run replaces 1 unperturbed + 66 perturbed runs.
            S_pert, _ = run_dynamics(C, S0, Ib0, noise, dI=dI, dI_steps=pert_steps)

            # CHANGED: BOLD effect of the perturbation = HRF-convolved *difference* in S.
            # The convolution is linear, so unknown pre-window history cancels exactly.
            # Old (this script's previous version): a single einsum dot product at the readout
            # time only. The result at readout_idx is identical; this version gives the whole
            # time course. Old original code: convolved each full run and indexed B[4].
            dS = S_pert - S_pert[:, :1, :]  # (pert_n, K, N); condition 0 is all zeros
            dB = signal.oaconvolve(dS, KERNEL[:pert_n, None, None], axes=0)[:pert_n]
            realEC += dB[
                readout_idx, 1:
            ]  # perturbed minus unperturbed, per source node

            if SAVE_PERT_TS:
                # ADDED: full BOLD for every condition = true unperturbed BOLD from the main run
                # (real HRF history, no zero-padding bias) + the perturbation effect.
                # Sanity check: condition 0 must reproduce the main run's neural activity.
                assert np.allclose(
                    S_pert[:, 0, :], S_fine[i0 : i0 + pert_n], atol=1e-6
                ), "unperturbed window does not match the main run"
                B_win = B_fine[i0 : i0 + pert_n]  # (pert_n, N)
                # CHANGED: old version saved B_win + dB together as float32. BOLD is ~490, where
                # float32 resolves only ~3e-5, so the ~1e-4 perturbation effect came out as a
                # quantised staircase. Now the baseline stays float64 and the difference is saved
                # separately (float32 is fine for a small number), so no precision is lost.
                unpert_list.append(B_win[::ts_dec])  # (n_t, N)
                dbold_list.append(
                    dB[::ts_dec, 1:].transpose(1, 0, 2).astype(np.float32)
                )  # (N_source, n_t, N)

        realEC = realEC / len(pert_starts)
        np.savetxt(OUT_DIR / f"real_EC_seed_{random_seed:03d}.txt", realEC)

        if SAVE_PERT_TS:
            # ADDED: one file per seed. float32 + compression keeps it to roughly 10-20 MB.
            np.savez_compressed(
                OUT_DIR / f"pert_bold_seed_{random_seed:03d}.npz",
                # CHANGED: old file had one array bold[s, k, t, j] (float32).
                # bold_unpert[s, t, j]   : unperturbed BOLD (float64)
                # dbold[s, i, t, j]      : BOLD(node i perturbed) - BOLD(unperturbed)
                # perturbed trace        = bold_unpert[:, None] + dbold
                bold_unpert=np.stack(unpert_list),
                dbold=np.stack(dbold_list),
                t=np.arange(0, pert_n, ts_dec) * dt,  # seconds after the restored state
                pert_starts=np.array(pert_starts),  # TR index of each start point
                state_time_s=np.array(
                    [(start + (p - 1) * step) * dt for p in pert_starts]
                ),
                pert_di=PERT_DI,
            )
        print(f"seed {random_seed:03d} done ({len(pert_starts)} start points)")


if __name__ == "__main__":
    main()
