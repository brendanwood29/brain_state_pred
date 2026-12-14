import math
from multiprocessing import Pool

import numpy as np
from scipy.io import loadmat

# changed for performance: removed unused imports (matplotlib, pandas, signal, winsorize, Path)
# and torch. The GPU convolution is replaced by computing BOLD only at the samples that are
# actually used (see bold_at below), so torch / device are no longer needed.

# Globals
load_data = loadmat("validation/val_data/WBM_simulation_data/Human_66.mat")
C = np.array(load_data["C"])
anat_labels = load_data["anat_lbls"]
order = np.array(load_data["Order"][0]) - 1
C = (C[order].T)[order].T
anat_labels = anat_labels[order]
with open("validation/val_data/WBM_simulation_data/66p_labels.txt", "w") as f:
    for label in anat_labels:
        f.write(label + "\n")

C = C  # structural connectivity
N = C.shape[0]  # number of nodes
w = 0.55  # self-excitation scaling factor
G = 3.5  # long-range scaling factor
JN = 0.2609  # overall excitatory strength
I0 = 0.3255  # mean of background input
tau0 = 0.002  # noise time constant
sigma = 0.005  # noise amplitude
tauS = 0.1  # synaptic time constant
gamma = 0.641  # saturation factor for gating variable
dt = 0.002  # dt of Newton's method

# --- Speed settings (these do not change the model) -------------------------
# Precision of the HRF convolution. The original did it in float32 (torch), so float32 is
# the default here to stay comparable. Set to np.float64 for a more accurate BOLD.
BOLD_DTYPE = np.float32
# Number of seeds to run in parallel. 1 = same serial behaviour as before.
# If > 1, set OMP_NUM_THREADS=1 first and expect ~1 GB RAM per worker.
N_WORKERS = 15

# changed for performance: constants that were recomputed on every time step.
WJN = w * JN  # was: w * JN * S[idx - 1] (w * JN evaluated each step; same value)
GJN_C = (
    G * JN * C
)  # was: G * JN * C @ S[idx - 1] (N x N multiply every step; same value)
NOISE_SCALE = np.sqrt(tau0) * sigma  # was: np.sqrt(tau0) * sigma * Ib_in[idx] each step


def F(I, a=270.0, b=108.0, d=0.154):
    "Transfer function used to determine population-firing rate r with synaptic input I"

    # changed for performance: (a * I - b) was evaluated twice; now once (identical values).
    x = a * I - b
    return x / (1.0 - np.exp(-d * x))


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


# changed for performance: the kernel was rebuilt, truncated, flipped and copied to the GPU
# on every data_simulation call (67 times per perturbation start point). Built once here.
# Values are identical: np.arange(n) * dt equals np.arange(0, T, dt)[:n].
KERNEL = fbold(np.arange(int(60 / dt)) * dt).astype(BOLD_DTYPE)


def bold_at(S_cast, kernel, j):
    """
    BOLD at fine index j: sum_m kernel[m] * S[j - m], with zero history before index 0.
    Same quantity the original zero-padded conv1d produced at index j.
    """
    lo = max(0, j - len(kernel) + 1)
    hist = S_cast[lo : j + 1]
    kern = kernel[j - lo :: -1]
    return np.tensordot(kern, hist, axes=(0, 0))


def simulate_neural(
    nt, S_start, Ib_start, Ib_in, start=None, step=None, pert_add=None, n_pert=0
):
    """
    The original Euler loop, unchanged in maths. S_start / Ib_start can be a single state (N,)
    or a batch of K conditions (K, N); the batch shares Ib_in.
    changed for performance: batching lets the 66 perturbed runs + the unperturbed run
    (67 separate data_simulation calls per start point) share one loop.
    pert_add (K, N) is added to Ib_in[idx] for idx < n_pert, exactly like the original
    Ib_in_pert[: int(0.1 / dt)] += perturb.
    """
    # changed for performance: r (nt, N) and IB (nt, N) were stored in full but only
    # r[idx] and IB[start::step] were ever used.
    S = np.zeros((nt,) + S_start.shape)
    S[0] = S_start
    Ib = Ib_start
    Ib_saved = []
    if start == 0:
        Ib_saved.append(Ib)  # IB[0] = Ib

    for idx in range(1, nt):
        S_prev = S[idx - 1]
        I = WJN * S_prev + (GJN_C @ S_prev.T).T + Ib
        r = F(I)
        S[idx] = S_prev + dt * (gamma * r * (1 - S_prev) - S_prev / tauS)
        inp = Ib_in[idx]
        if pert_add is not None and idx < n_pert:
            inp = inp + pert_add
        Ib = Ib + (dt / tau0) * (-(Ib - I0) + NOISE_SCALE * inp)
        if start is not None and idx >= start and (idx - start) % step == 0:
            Ib_saved.append(Ib)

    return S, Ib_saved


def data_simulation(T, S_start, Ib_start, Ib_in, start, step):

    range_t = np.arange(0, T, dt)
    nt = range_t.size

    S, Ib_saved = simulate_neural(nt, S_start, Ib_start, Ib_in, start=start, step=step)
    S_res = S[start::step]
    Ib_res = np.array(Ib_saved)

    # changed for performance: only B[start::step] is returned, so BOLD is computed only at
    # those samples instead of convolving the whole series for every node on the GPU.
    S_cast = S.astype(BOLD_DTYPE)
    B_res = np.stack([bold_at(S_cast, KERNEL, j) for j in range(start, nt, step)])

    return S_res, Ib_res, B_res


def perturbation_responses(T, S_start, Ib_start, Ib_in_unpert, start, step):
    """
    Returns an (N, N) array: [i] = B_pert[4] - B_unpert[4] for a perturbation of node i.
    changed for performance: replaces 1 unperturbed + N perturbed data_simulation calls,
    the N copies of Ib_in_unpert and the full BOLD convolution of each run.
    """
    nt = np.arange(0, T, dt).size
    K = N + 1  # condition 0 = unperturbed, conditions 1..N = node i perturbed
    n_pert = int(0.1 / dt)
    pert_add = np.zeros((K, N))
    pert_add[np.arange(1, K), np.arange(N)] = 5.0

    S, _ = simulate_neural(
        nt,
        np.tile(S_start, (K, 1)),
        np.tile(Ib_start, (K, 1)),
        Ib_in_unpert,
        pert_add=pert_add,
        n_pert=n_pert,
    )

    j = start + 4 * step  # fine index of B[start::step][4]
    if j >= nt:
        raise IndexError("pert_T is too short for B_unpert[4]")
    B = bold_at(S[: j + 1].astype(BOLD_DTYPE), KERNEL, j)  # (K, N)
    return B[1:] - B[0]


def run_seed(random_seed):
    TR = 0.72
    step = int(TR / dt)
    start = step - 1
    T = int(TR * 12000)
    S_start = np.zeros(N)
    r_start = np.zeros(N)
    np.random.seed(random_seed)
    Ib_in = np.random.randn(int(T / dt), N)
    Ib_start = sigma * Ib_in[0]
    S_res, Ib_res, B_res = data_simulation(T, S_start, Ib_start, Ib_in, start, step)
    np.savetxt(
        "./sim_data/dynamics_raw_T_"
        + str(T)
        + "_TR_"
        + str(int(1000 * TR))
        + "_seed_"
        + "{:03d}".format(random_seed)
        + ".txt",
        B_res,
    )

    pert_step = 500
    pert_T = 5
    pert_start_list = list(range(2000, B_res.shape[0] - int(pert_T / TR), pert_step))
    realEC = np.zeros((N, N))
    for pert_start in pert_start_list:
        S_start = S_res[pert_start - 1]
        Ib_start = Ib_res[pert_start - 1]
        Ib_in_unpert = Ib_in[
            start + pert_start * step : start + pert_start * step + int(pert_T / dt),
            :,
        ]
        realEC = realEC + perturbation_responses(
            pert_T, S_start, Ib_start, Ib_in_unpert, start, step
        )
    realEC = realEC / len(pert_start_list)
    np.savetxt(
        "./sim_data/real_EC_seed_" + "{:03d}".format(random_seed) + ".txt", realEC
    )


def main():
    seeds = range(10)
    if N_WORKERS > 1:
        # changed for performance: seeds are independent, so they can run in parallel.
        with Pool(N_WORKERS) as pool:
            pool.map(run_seed, seeds)
    else:
        for random_seed in seeds:
            run_seed(random_seed)


if __name__ == "__main__":
    main()
