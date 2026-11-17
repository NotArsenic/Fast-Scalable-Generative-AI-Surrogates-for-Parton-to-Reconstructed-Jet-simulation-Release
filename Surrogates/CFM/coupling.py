"""
Noise-target couplings for CFM training (coupling study).

A coupling reorders the noise draws ``x0`` within a batch. The (conditioner,
target) rows are never re-paired: ``c`` and ``y`` are read, never permuted.
``independent`` (the default) leaves x0 in draw order and consumes no random
numbers, so training is bit-identical to the code without couplings.

Costs are squared Euclidean distances in standardised target space, i.e. each
dimension divided by the noise scale (the train-split target std):

    C[i, j] = sum_d ((x0[i, d] - y[j, d]) / noise_scale[d]) ** 2

``minibatch_ot`` solves one assignment problem per (chunk of the) batch.
``ptbinned_ot`` additionally restricts pairing to rows that share a parton
log-pT bin, so the coupling cannot leak conditional information across pT.
``flavourbinned_ot`` restricts it to rows of the same flavour group (uds, c,
b, g), and ``flavourptbinned_ot`` to rows sharing both the group and the pT bin.
``conditional_ot`` pairs over the whole (chunk of the) batch but adds the
conditioner distance to the cost (conditional OT, with the distance restricted
to the informative features ``COND_DISTANCE_FEATURES``; ``ot_cond_features=all``
uses every conditioner column instead):
    C[i, j] = sum_d ((x0[i, d] - y[j, d]) / noise_scale[d]) ** 2
              + ot_beta * sum_k (c[i, k] - c[j, k]) ** 2
x0[i] is drawn for row i, so c[i] is the conditioner it starts from. ot_beta -> 0
is ``minibatch_ot``; ot_beta -> infinity keeps every x0 in its own row, which is
``independent``.
Every OT coupling reports the fraction of rows whose x0 was moved to another row
(``repaired_frac``) beside the transport cost.

``sinkhorn_log`` and ``sample_from_plan`` (``ot_solver=sinkhorn``) have no
S1/geodesic phi handling: this cost is plain squared Euclidean, and the OT
problem here is between noise draws, not phi-valued angles. Both
functions consume randomness only through torch's default (global) RNG --
they never take an explicit ``generator`` -- so a Sinkhorn-coupled run resumes
bit-identically: ``common.resume.rng_state``/``set_rng_state`` save and
restore exactly that global stream (torch CPU + CUDA, in ``train.py``'s
epoch loop, immediately after training and validation for the epoch).
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.settings import PT_EDGES  # noqa: E402

# Default (independent coupling) value of every coupling option.
COUPLING_DEFAULTS = {
    "coupling": "independent",
    "ot_solver": "exact",
    "ot_batch_size": None,
    "ot_binning": "edges",
    "ot_pt_bin_edges": None,  # None: common.settings.PT_EDGES
    "ot_n_buckets": 16,
    "ot_reg": 0.01,
    "ot_iters": 50,
    "ot_beta": None,  # conditional_ot only: weight of the conditioner distance
    "ot_cond_features": "informative",  # conditional_ot only
}
COUPLINGS = (
    "independent",
    "minibatch_ot",
    "ptbinned_ot",
    "flavourbinned_ot",
    "flavourptbinned_ot",
    "conditional_ot",
)
OT_SOLVERS = ("exact", "sinkhorn")
OT_BINNINGS = ("edges", "quantile")
OT_COND_FEATURES = ("informative", "all")
PT_BINNED = ("ptbinned_ot", "flavourptbinned_ot")
FLAVOUR_BINNED = ("flavourbinned_ot", "flavourptbinned_ot")

# Flavour groups for the flavour-binned couplings: the light quarks share one.
FLAVOUR_GROUPS = {
    "uds": ("flav_d", "flav_u", "flav_s"),
    "c": ("flav_c",),
    "b": ("flav_b",),
    "g": ("flav_g",),
}

# Conditioner columns in the conditional_ot distance ("informative"): the
# kinematics, pileup and flavour. log_cosh_eta is left out (a monotone function
# of abs_eta, it would count eta twice), and so are the 16 Fourier-phi features,
# which carry no information on the response.
COND_DISTANCE_FEATURES = (
    "log_pt", "abs_eta", "nTrueInt_std",
    "flav_d", "flav_u", "flav_s", "flav_c", "flav_b", "flav_g",
)


def coupling_settings(cfg: dict) -> dict:
    """Effective coupling options: values from ``cfg`` over the defaults."""
    return {
        k: (cfg[k] if cfg.get(k) is not None else default)
        for k, default in COUPLING_DEFAULTS.items()
    }


# --------------------------------------------------------------------------
# Sinkhorn solver. The cost here is plain squared Euclidean; the
# bucketing/assignment logic in ``Coupler`` below permutes x0 only, never the
# conditioner or the target.
# --------------------------------------------------------------------------


def sinkhorn_log(cost: torch.Tensor, reg: float = 0.01, max_iter: int = 50) -> torch.Tensor:
    """Log-domain Sinkhorn for entropic-regularised OT. Assumes uniform marginals."""
    N = cost.shape[0]
    log_K = -cost / reg

    log_u = torch.zeros(N, dtype=cost.dtype, device=cost.device)
    log_v = torch.zeros(N, dtype=cost.dtype, device=cost.device)

    for _ in range(max_iter):
        log_u = -torch.logsumexp(log_K + log_v.unsqueeze(0), dim=1)
        log_v = -torch.logsumexp(log_K + log_u.unsqueeze(1), dim=0)

    return log_u.unsqueeze(1) + log_K + log_v.unsqueeze(0)


def sample_from_plan(log_pi: torch.Tensor) -> torch.Tensor:
    """Sample a permutation of target indices from the OT plan without replacement.

    Draws only from torch's default (global) RNG -- see the module docstring.
    """
    N = log_pi.shape[0]
    log_pi_row = log_pi - torch.logsumexp(log_pi, dim=1, keepdim=True)
    probs = log_pi_row.exp()

    indices = torch.empty(N, dtype=torch.long, device=log_pi.device)
    available = torch.ones(N, dtype=torch.bool, device=log_pi.device)
    row_order = torch.randperm(N, device=log_pi.device)

    for row in row_order:
        row_probs = probs[row] * available.float()
        row_sum = row_probs.sum()
        if row_sum > 0:
            row_probs = row_probs / row_sum
        else:
            row_probs = available.float() / available.float().sum()
        col = torch.multinomial(row_probs.unsqueeze(0), 1).squeeze()
        indices[row] = col
        available[col] = False

    return indices


# --------------------------------------------------------------------------
# Cost helpers
# --------------------------------------------------------------------------


def _elementwise_cost(x0: torch.Tensor, y: torch.Tensor, noise_scale: torch.Tensor) -> torch.Tensor:
    """Row-wise squared normalised distance, shape (B,)."""
    diff = (x0 - y) / noise_scale
    return diff.pow(2).sum(-1)


def _pairwise_cost_torch(x0: torch.Tensor, y: torch.Tensor, noise_scale: torch.Tensor) -> torch.Tensor:
    """Full (n, n) pairwise cost matrix, on x0's device/dtype (for Sinkhorn)."""
    diff = (x0.unsqueeze(1) - y.unsqueeze(0)) / noise_scale.view(1, 1, -1)
    return diff.pow(2).sum(-1)


def _exact_perm(
    x0: torch.Tensor,
    y: torch.Tensor,
    noise_scale: torch.Tensor,
    c: torch.Tensor | None = None,
    beta: float = 0.0,
) -> torch.Tensor:
    """Minimum-cost assignment permutation of x0, solved deterministically on the
    CPU in float64 (linear_sum_assignment has to run on the CPU anyway). Returns
    a long tensor of indices on x0's original device. With ``beta > 0``, ``c``
    (the conditioner columns of the distance, one row per x0/y row) adds
    ``beta * |c[i] - c[j]|^2`` to the cost of moving x0[i] to row j."""
    x0_np = x0.detach().to("cpu", dtype=torch.float64).numpy()
    y_np = y.detach().to("cpu", dtype=torch.float64).numpy()
    scale_np = noise_scale.detach().to("cpu", dtype=torch.float64).numpy()
    diff = (x0_np[:, None, :] - y_np[None, :, :]) / scale_np[None, None, :]
    cost = (diff ** 2).sum(-1)
    if beta > 0:
        c_np = c.detach().to("cpu", dtype=torch.float64).numpy()
        dc = c_np[:, None, :] - c_np[None, :, :]
        cost = cost + beta * (dc ** 2).sum(-1)
    _row_ind, col_ind = linear_sum_assignment(cost)
    # col_ind is a permutation of 0..n-1: x0[i] is assigned to y[col_ind[i]].
    # argsort(col_ind) is its inverse: x0[argsort(col_ind)] aligns with y in
    # its original row order.
    perm = np.argsort(col_ind)
    return torch.as_tensor(perm, dtype=torch.long, device=x0.device)


def _sinkhorn_perm(x0: torch.Tensor, y: torch.Tensor, noise_scale: torch.Tensor, reg: float, iters: int) -> torch.Tensor:
    cost = _pairwise_cost_torch(x0, y, noise_scale)
    with torch.no_grad():
        log_pi = sinkhorn_log(cost, reg=reg, max_iter=iters)
        perm = sample_from_plan(log_pi)
    return perm


class Coupler:
    """Callable ``(x0, y, c) -> (x0 reordered, info)``.

    ``info`` is ``None`` for ``independent``. The OT couplings return a dict with
    the batch's mean transport cost under the chosen pairing and under the
    identity pairing.
    """

    def __init__(self, cfg: dict, noise_scale: torch.Tensor, stats: dict):
        self.settings = coupling_settings(cfg)
        s = self.settings
        if s["coupling"] not in COUPLINGS:
            raise ValueError(f"coupling must be one of {COUPLINGS}, got {s['coupling']!r}")
        if s["ot_solver"] not in OT_SOLVERS:
            raise ValueError(f"ot_solver must be one of {OT_SOLVERS}, got {s['ot_solver']!r}")
        if s["ot_binning"] not in OT_BINNINGS:
            raise ValueError(f"ot_binning must be one of {OT_BINNINGS}, got {s['ot_binning']!r}")
        if s["ot_batch_size"] is not None and s["ot_batch_size"] < 1:
            raise ValueError(f"ot_batch_size must be a positive int or None, got {s['ot_batch_size']!r}")
        if s["ot_cond_features"] not in OT_COND_FEATURES:
            raise ValueError(
                f"ot_cond_features must be one of {OT_COND_FEATURES}, got {s['ot_cond_features']!r}"
            )
        self.noise_scale = noise_scale
        self.stats = stats
        self._bin_edges_z = None
        self._flavour_cols = None
        self._cond_cols = None
        cond_names = list(stats.get("cond_names") or [])

        if s["coupling"] == "conditional_ot":
            if s["ot_beta"] is None or not float(s["ot_beta"]) > 0:
                raise ValueError(
                    f"conditional_ot needs ot_beta > 0, got {s['ot_beta']!r} "
                    "(ot_beta = 0 is minibatch_ot)"
                )
            if s["ot_solver"] != "exact":
                raise ValueError("conditional_ot is implemented for ot_solver='exact' only")
            names = COND_DISTANCE_FEATURES if s["ot_cond_features"] == "informative" else cond_names
            missing = [n for n in names if n not in cond_names]
            if missing or not names:
                raise ValueError(
                    f"conditional_ot: conditioner columns {missing or names} are missing "
                    f"from stats['cond_names'] ({cond_names})"
                )
            self._cond_cols = [cond_names.index(n) for n in names]
        elif s["ot_beta"] is not None or s["ot_cond_features"] != COUPLING_DEFAULTS["ot_cond_features"]:
            raise ValueError(
                "ot_beta and ot_cond_features only apply to coupling='conditional_ot' "
                f"(got coupling={s['coupling']!r})"
            )

        if s["coupling"] in FLAVOUR_BINNED:
            missing = [n for cols in FLAVOUR_GROUPS.values() for n in cols if n not in cond_names]
            if missing:
                raise ValueError(
                    f"{s['coupling']} needs the flavour block; {missing} are missing "
                    f"from stats['cond_names'] ({cond_names})"
                )
            self._flavour_cols = [
                [cond_names.index(n) for n in cols] for cols in FLAVOUR_GROUPS.values()
            ]

        if s["coupling"] in PT_BINNED:
            if not cond_names or cond_names[0] != "log_pt":
                raise ValueError(
                    f"{s['coupling']} requires stats['cond_names'][0] == 'log_pt' "
                    f"(got {cond_names!r}); the conditioner is z-scored and "
                    "must never be exponentiated."
                )
            if s["ot_binning"] == "edges":
                edges_gev = (
                    list(s["ot_pt_bin_edges"])
                    if s["ot_pt_bin_edges"] is not None
                    else list(PT_EDGES)
                )
                edges_gev = [float(e) for e in edges_gev]
                if len(edges_gev) < 2:
                    raise ValueError("ot_pt_bin_edges must have at least 2 edges")
                if any(e <= 0 for e in edges_gev):
                    raise ValueError("ot_pt_bin_edges must be positive (GeV; they are logged)")
                if edges_gev != sorted(edges_gev):
                    raise ValueError("ot_pt_bin_edges must be strictly ascending")
                log_pt_mean = stats["log_pt_mean"]
                log_pt_std = stats["log_pt_std"]
                self._bin_edges_z = [
                    (np.log(e) - log_pt_mean) / (log_pt_std + 1e-8) for e in edges_gev
                ]
                # Record the effective edges (GeV) back into settings, so the
                # checkpoint config / metrics.json:model_settings show what was
                # actually used, never a bare None.
                s["ot_pt_bin_edges"] = edges_gev

    @property
    def is_identity(self) -> bool:
        return self.settings["coupling"] == "independent"

    # -- bin assignment ----------------------------------------------------

    def _bin_ids_edges(self, c: torch.Tensor) -> torch.Tensor:
        z = c[:, 0].contiguous()
        edges = torch.as_tensor(self._bin_edges_z, dtype=z.dtype, device=z.device)
        n_bins = edges.shape[0] - 1
        idx = torch.searchsorted(edges, z, right=True) - 1
        at_right_edge = z == edges[-1]
        idx = torch.where(at_right_edge, torch.full_like(idx, n_bins - 1), idx)
        outside = (idx < 0) | (idx >= n_bins)
        if outside.any():
            bad = z[outside]
            raise ValueError(
                f"ptbinned_ot: {int(outside.sum())} row(s) fall outside the pT bin "
                f"edges (z-scored log_pt range [{float(edges[0]):.4f}, "
                f"{float(edges[-1]):.4f}]); got z in "
                f"[{float(bad.min()):.4f}, {float(bad.max()):.4f}]"
            )
        return idx, n_bins

    def _pt_bin_ids(self, c: torch.Tensor):
        if self.settings["ot_binning"] == "edges":
            return self._bin_ids_edges(c)
        return self._bin_ids_quantile(c)

    def _flavour_ids(self, c: torch.Tensor):
        """Flavour group (index into FLAVOUR_GROUPS) of every row."""
        ids = torch.full((c.shape[0],), -1, dtype=torch.long, device=c.device)
        for g, cols in enumerate(self._flavour_cols):
            ids[c[:, cols].sum(dim=1) > 0.5] = g
        if (ids < 0).any():
            raise ValueError(f"{int((ids < 0).sum())} row(s) have no flavour one-hot set")
        return ids, len(self._flavour_cols)

    def _bin_ids_quantile(self, c: torch.Tensor):
        B = c.shape[0]
        K = max(1, min(self.settings["ot_n_buckets"], B))
        z = c[:, 0]
        ranks = z.argsort().argsort()
        bucket_ids = (ranks.double() * K / B).long().clamp(max=K - 1)
        return bucket_ids, K

    # -- OT within one group of original-batch indices ---------------------

    def _beta(self) -> float:
        return float(self.settings["ot_beta"]) if self._cond_cols is not None else 0.0

    def _solve_chunk(self, x0: torch.Tensor, y: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        n = x0.shape[0]
        if n < 2:
            return torch.arange(n, dtype=torch.long, device=x0.device)
        if self.settings["ot_solver"] == "exact":
            c_dist = c[:, self._cond_cols] if self._cond_cols is not None else None
            return _exact_perm(x0, y, self.noise_scale, c_dist, self._beta())
        return _sinkhorn_perm(
            x0, y, self.noise_scale, self.settings["ot_reg"], self.settings["ot_iters"]
        )

    def _chunks_of(self, idx: torch.Tensor) -> list:
        """Consecutive pieces of ``idx`` (kept in batch order) of at most
        ``ot_batch_size`` rows each, or the whole group when ``None``. Pieces
        with fewer than 2 rows are dropped (they keep the identity)."""
        chunk_size = self.settings["ot_batch_size"]
        n = idx.shape[0]
        step = chunk_size if chunk_size is not None else n
        pieces = []
        for start in range(0, n, max(step, 1)):
            end = n if chunk_size is None else min(start + chunk_size, n)
            piece = idx[start:end]
            if piece.shape[0] >= 2:
                pieces.append(piece)
        return pieces

    def __call__(self, x0: torch.Tensor, y: torch.Tensor, c: torch.Tensor):
        if self.is_identity:
            return x0, None

        B = x0.shape[0]
        perm = torch.arange(B, dtype=torch.long, device=x0.device)

        coupling = self.settings["coupling"]
        if coupling in ("minibatch_ot", "conditional_ot"):
            groups = [torch.arange(B, dtype=torch.long, device=x0.device)]
        elif coupling in ("ptbinned_ot", "flavourbinned_ot", "flavourptbinned_ot"):
            if coupling == "ptbinned_ot":
                bin_ids, n_bins = self._pt_bin_ids(c)
            elif coupling == "flavourbinned_ot":
                bin_ids, n_bins = self._flavour_ids(c)
            else:
                pt_ids, n_pt = self._pt_bin_ids(c)
                flav_ids, n_flav = self._flavour_ids(c)
                bin_ids, n_bins = flav_ids * n_pt + pt_ids, n_flav * n_pt
            groups = [torch.where(bin_ids == k)[0] for k in range(n_bins)]
            groups = [g for g in groups if g.shape[0] > 0]
        else:  # pragma: no cover (already validated in __init__)
            raise NotImplementedError(coupling)

        # Flatten every group's consecutive chunks into one list of
        # independent OT problems -- each is solved exactly the same way
        # whether run sequentially or (exact solver only) in parallel.
        chunks = [piece for group in groups for piece in self._chunks_of(group)]

        if self.settings["ot_solver"] == "exact" and len(chunks) > 1:
            # linear_sum_assignment releases the GIL (measured ~2.5-3.3x
            # speedup on 16 independent 1024x1024 problems with 4-8 threads,
            # permutations identical to solving sequentially), and the exact
            # solver consumes no RNG, so running independent chunks across
            # threads changes only wall time, never the result.
            beta = self._beta()
            local_perms = list(self._executor().map(
                lambda piece: _exact_perm(
                    x0[piece],
                    y[piece],
                    self.noise_scale,
                    c[piece][:, self._cond_cols] if self._cond_cols is not None else None,
                    beta,
                ),
                chunks,
            ))
        else:
            # Sinkhorn must stay strictly sequential: it draws from torch's
            # shared global RNG, which is not thread-safe to call concurrently
            # (see the module docstring on resume bit-identity).
            local_perms = [self._solve_chunk(x0[piece], y[piece], c[piece]) for piece in chunks]

        for piece, local_perm in zip(chunks, local_perms):
            perm[piece] = piece[local_perm]

        x0_new = x0[perm]
        info = {
            "cost": float(_elementwise_cost(x0_new, y, self.noise_scale).mean().item()),
            "cost_identity": float(_elementwise_cost(x0, y, self.noise_scale).mean().item()),
            "repaired_frac": float(
                (perm != torch.arange(B, dtype=torch.long, device=perm.device)).float().mean().item()
            ),
        }
        return x0_new, info

    def _executor(self):
        ex = getattr(self, "_thread_executor", None)
        if ex is None:
            import os
            from concurrent.futures import ThreadPoolExecutor

            workers = min(max(os.cpu_count() or 4, 1), 8)
            ex = ThreadPoolExecutor(max_workers=workers)
            self._thread_executor = ex
        return ex
