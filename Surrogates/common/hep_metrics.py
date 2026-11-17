"""
Fréchet and kernel physics distances (FPD, KPD) and a classifier two-sample test
(AUC), after Kansal et al., "Evaluating generative models in high energy
physics", Phys. Rev. D 107, 076017 (2023), arXiv:2211.10295.

``fpd`` and ``kpd`` are ports of the JetNet reference implementation
(``jetnet.evaluation.gen_metrics``): same estimators, defaults and random
batching, in numpy instead of numba. The classifier is the paper's Appendix D.1
fully connected network.

Every metric is computed on two feature sets:

* ``target``: the 4 generated targets, a marginal comparison as in the paper;
* ``joint``: the source object's physical (log pT, |eta|, nTrueInt) followed by
  the 4 targets, with the real and generated rows of an event sharing its
  conditioner. Only this set is sensitive to conditional collapse.
"""

import warnings

import numpy as np
import torch
import torch.nn as nn
from scipy import linalg
from scipy.optimize import curve_fit
from scipy.stats import iqr, rankdata

from . import settings
from .features import TARGET_NAMES

JOINT_COND_NAMES = ["log_pt", "abs_eta", "nTrueInt"]
FPD_RECOMMENDED_N = 50_000


def joint_condition_features(pt, eta, n_true_int) -> np.ndarray:
    """Physical conditioning features for the ``joint`` set, shape (N, 3)."""
    return np.stack(
        [
            np.log(np.asarray(pt, dtype=np.float64)),
            np.abs(np.asarray(eta, dtype=np.float64)),
            np.asarray(n_true_int, dtype=np.float64),
        ],
        axis=1,
    )


# FPD / KPD: ports of jetnet.evaluation.gen_metrics
def normalise_features(X, Y=None):
    """Scale every feature by its maximum absolute value in ``X`` (the real sample)."""
    maxes = np.max(np.abs(X), axis=0)
    maxes[maxes == 0] = 1  # don't normalise features which are identically 0
    return (X / maxes, Y / maxes) if Y is not None else X / maxes


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    """||mu1 - mu2||^2 + Tr(C1 + C2 - 2 sqrt(C1 C2)) between two Gaussians (Sutherland's stable form)."""
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2

    # The product might be almost singular. (JetNet passes disp=False, which only
    # suppressed an error-estimate printout; SciPy >= 1.18 no longer takes it.)
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # numerical error might give a slight imaginary component
    if np.iscomplexobj(covmean):
        if not (
            np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3)
            or np.isclose(np.trace(covmean.imag) / np.trace(covmean.real), 0, atol=1e-3)
        ):
            warnings.warn(
                "Large imaginary components in covariance matrix while calculating "
                f"Fréchet distance Im: {np.trace(covmean.imag):.2f} Re: {np.trace(covmean.real):.2f}",
                RuntimeWarning,
                stacklevel=2,
            )
        covmean = covmean.real

    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def _linear(x, intercept, slope):
    return intercept + slope * x


def fpd(
    real,
    gen,
    min_samples: int = 20_000,
    max_samples: int = 50_000,
    num_batches: int = 20,
    num_points: int = 10,
    normalise: bool = True,
    seed: int = 42,
) -> tuple[float, float]:
    """Value and error of the Fréchet physics distance.

    FGD at ``num_points`` batch sizes spaced evenly in 1/N between
    ``min_samples`` and ``max_samples`` (``num_batches`` draws each, with
    replacement), extrapolated linearly to 1/N -> 0; the error is that of the
    intercept.
    """
    X = np.asarray(real, dtype=np.float64)
    Y = np.asarray(gen, dtype=np.float64)
    if normalise:
        X, Y = normalise_features(X, Y)

    # regular intervals in 1/N
    batches = (1 / np.linspace(1.0 / min_samples, 1.0 / max_samples, num_points)).astype("int32")
    rng = np.random.default_rng(seed)
    vals = []
    for batch_size in batches:
        val_points = []
        for _ in range(num_batches):
            rand1 = rng.choice(len(X), size=batch_size)
            rand2 = rng.choice(len(Y), size=batch_size)
            s1, s2 = X[rand1], Y[rand2]
            val_points.append(
                frechet_distance(
                    np.mean(s1, axis=0),
                    np.cov(s1, rowvar=False),
                    np.mean(s2, axis=0),
                    np.cov(s2, rowvar=False),
                )
            )
        vals.append(np.mean(val_points))

    params, covs = curve_fit(_linear, 1 / batches, vals, bounds=([0, 0], [np.inf, np.inf]))
    return float(params[0]), float(np.sqrt(np.diag(covs)[0]))


def _poly_kernel_pairwise(X, Y, degree: int) -> np.ndarray:
    gamma = 1.0 / X.shape[-1]
    return (X @ Y.T * gamma + 1.0) ** degree


def mmd_poly_unbiased(X, Y, degree: int = 4) -> float:
    """Unbiased quadratic-time MMD^2 with the kernel (x.y/d + 1)^degree."""
    XX = _poly_kernel_pairwise(X, X, degree)
    YY = _poly_kernel_pairwise(Y, Y, degree)
    XY = _poly_kernel_pairwise(X, Y, degree)
    m, n = XX.shape[0], YY.shape[0]
    return float(
        (XX.sum() - np.trace(XX)) / (m * (m - 1))
        + (YY.sum() - np.trace(YY)) / (n * (n - 1))
        - 2 * np.mean(XY)
    )


def kpd(
    real,
    gen,
    num_batches: int = 10,
    batch_size: int = 5_000,
    normalise: bool = True,
    seed: int = 42,
    degree: int = 4,
) -> tuple[float, float]:
    """Median and error (half the 16-84 percentile range) of the kernel physics distance."""
    X = np.asarray(real, dtype=np.float64)
    Y = np.asarray(gen, dtype=np.float64)
    if normalise:
        X, Y = normalise_features(X, Y)

    vals = []
    for i in range(num_batches):
        rng = np.random.default_rng(seed + i * 1000)
        rand1 = rng.choice(len(X), size=batch_size)
        rand2 = rng.choice(len(Y), size=batch_size)
        vals.append(mmd_poly_unbiased(X[rand1], Y[rand2], degree))

    return float(np.median(vals)), float(iqr(vals, rng=(16.275, 83.725)) / 2)


# Classifier two-sample test
def roc_auc(scores, labels) -> float:
    """Exact ROC AUC (Mann-Whitney U with average ranks for ties); labels are 0/1."""
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.asarray(labels) == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _fcn(in_dim: int) -> nn.Module:
    """Appendix D.1: two hidden layers of 128 with LeakyReLU(0.2); sigmoid output (in the loss)."""
    layers, d = [], in_dim
    for h in settings.HEP_CLF_HIDDEN:
        layers += [nn.Linear(d, h), nn.LeakyReLU(settings.HEP_CLF_LEAKY_SLOPE)]
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def _split(n: int, rng, test_frac: float, val_frac: float):
    idx = rng.permutation(n)
    n_test = int(round(n * test_frac))
    test, rest = idx[:n_test], idx[n_test:]
    n_val = int(round(len(rest) * val_frac))
    return rest[n_val:], rest[:n_val], test


def classifier_auc(
    real,
    gen,
    seed: int,
    device="cpu",
    paired: bool = True,
    max_events: int | None = None,
    max_epochs: int | None = None,
    patience: int | None = None,
) -> dict:
    """Train the Appendix D.1 classifier to separate ``real`` (label 1) from ``gen`` (label 0).

    ``paired``: row i of ``real`` and ``gen`` come from the same event, so the
    train/validation/test split is by event and both rows of an event land in the
    same split. Otherwise each sample is split on its own.

    One third of the events is held out as a test set; the rest is split 70/30
    into train and validation, as in the paper. Training stops once the
    validation AUC has not improved for ``patience`` epochs (``converged``) or
    at ``max_epochs`` (not converged). Reports the best validation AUC (the
    paper's number) and the test AUC at that epoch.
    """
    max_events = settings.HEP_CLF_MAX_EVENTS if max_events is None else max_events
    max_epochs = settings.HEP_CLF_MAX_EPOCHS if max_epochs is None else max_epochs
    patience = settings.HEP_CLF_PATIENCE if patience is None else patience
    real = np.asarray(real, dtype=np.float32)
    gen = np.asarray(gen, dtype=np.float32)
    rng = np.random.default_rng(seed)

    if paired:
        if len(real) != len(gen):
            raise ValueError("paired classifier test needs one generated row per real row")
        keep = rng.permutation(len(real))[: min(len(real), max_events)]
        real, gen = real[keep], gen[keep]
        tr, va, te = _split(len(real), rng, settings.HEP_CLF_TEST_FRAC, settings.HEP_CLF_VAL_FRAC)
        splits = {k: (real[s], gen[s]) for k, s in (("train", tr), ("val", va), ("test", te))}
    else:
        real = real[rng.permutation(len(real))[:max_events]]
        gen = gen[rng.permutation(len(gen))[:max_events]]
        sr = _split(len(real), rng, settings.HEP_CLF_TEST_FRAC, settings.HEP_CLF_VAL_FRAC)
        sg = _split(len(gen), rng, settings.HEP_CLF_TEST_FRAC, settings.HEP_CLF_VAL_FRAC)
        splits = {k: (real[sr[i]], gen[sg[i]]) for i, k in enumerate(("train", "val", "test"))}

    def stack(pair):
        r, g = pair
        x = np.concatenate([r, g]).astype(np.float32)
        y = np.concatenate([np.ones(len(r)), np.zeros(len(g))]).astype(np.float32)
        return x, y

    data = {k: stack(v) for k, v in splits.items()}
    mean = data["train"][0].mean(axis=0)
    std = data["train"][0].std(axis=0)
    std[std == 0] = 1.0
    tensors = {
        k: (
            torch.from_numpy((x - mean) / std).to(device),
            torch.from_numpy(y).to(device),
        )
        for k, (x, y) in data.items()
    }

    fork_devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):  # leave the caller's RNG untouched
        torch.manual_seed(seed)
        model = _fcn(tensors["train"][0].shape[1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=settings.HEP_CLF_LR)
        loss_fn = nn.BCEWithLogitsLoss()
        x_tr, y_tr = tensors["train"]
        gen_perm = torch.Generator(device="cpu").manual_seed(seed)
        val_hist, test_hist = [], []
        converged = False
        for _ in range(max_epochs):
            model.train()
            perm = torch.randperm(len(x_tr), generator=gen_perm).to(device)
            for start in range(0, len(x_tr), settings.HEP_CLF_BATCH):
                b = perm[start : start + settings.HEP_CLF_BATCH]
                opt.zero_grad(set_to_none=True)
                loss_fn(model(x_tr[b]).squeeze(1), y_tr[b]).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                for key, hist in (("val", val_hist), ("test", test_hist)):
                    x, y = tensors[key]
                    hist.append(roc_auc(model(x).squeeze(1).cpu().numpy(), y.cpu().numpy()))
            if len(val_hist) - 1 - int(np.argmax(val_hist)) >= patience:
                converged = True
                break

    best = int(np.argmax(val_hist))
    return {
        "auc_val_best": val_hist[best],
        "auc_test_at_best": test_hist[best],
        "best_epoch": best + 1,
        "epochs_run": len(val_hist),
        "converged": converged,
        "auc_val_history": val_hist,
        "n_train": int(len(tensors["train"][1])),
        "n_val": int(len(tensors["val"][1])),
        "n_test": int(len(tensors["test"][1])),
    }


# All three metrics on both feature sets
def evaluate_hep_metrics(y_true, y_gen, cond_phys, clf_seed: int, device="cpu") -> dict:
    """FPD, KPD and classifier AUC between truth and a model's single samples.

    ``y_true``, ``y_gen``: (N, 4) targets, row i of each from event i.
    ``cond_phys``: (N, 3) ``joint_condition_features`` of those events.
    Returns a flat dict for metrics.json (``hep_metrics``).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_gen = np.asarray(y_gen, dtype=np.float64)
    cond_phys = np.asarray(cond_phys, dtype=np.float64)
    if not (len(y_true) == len(y_gen) == len(cond_phys)):
        raise ValueError("y_true, y_gen and cond_phys must have one row per event")

    sets = {
        "target": (y_true, y_gen),
        "joint": (np.hstack([cond_phys, y_true]), np.hstack([cond_phys, y_gen])),
    }
    clf_name = {"target": "marginal", "joint": "conditional"}
    out = {"n_events": len(y_true), "fpd_recommended_n_met": len(y_true) >= FPD_RECOMMENDED_N}
    for name, (real, gen) in sets.items():
        out[f"fpd_{name}"], out[f"fpd_{name}_err"] = fpd(
            real, gen, seed=settings.HEP_SEED, **settings.HEP_FPD
        )
        out[f"kpd_{name}"], out[f"kpd_{name}_err"] = kpd(
            real, gen, seed=settings.HEP_SEED, degree=settings.HEP_KPD_DEGREE, **settings.HEP_KPD
        )
        clf = classifier_auc(real, gen, seed=clf_seed, device=device, paired=True)
        c = clf_name[name]
        out[f"clf_auc_{c}_val_best"] = clf["auc_val_best"]
        out[f"clf_auc_{c}_test"] = clf["auc_test_at_best"]
        out[f"clf_{c}_best_epoch"] = clf["best_epoch"]
        out[f"clf_{c}_epochs_run"] = clf["epochs_run"]
        out[f"clf_{c}_converged"] = clf["converged"]
        out[f"clf_{c}_auc_val_history"] = clf["auc_val_history"]
        out[f"clf_{c}_n_train_val_test"] = [clf["n_train"], clf["n_val"], clf["n_test"]]

    out["features_target"] = list(TARGET_NAMES)
    out["features_joint"] = JOINT_COND_NAMES + list(TARGET_NAMES)
    out["settings"] = {
        "fpd": dict(settings.HEP_FPD, normalise=True, seed=settings.HEP_SEED),
        "kpd": dict(settings.HEP_KPD, normalise=True, seed=settings.HEP_SEED, degree=settings.HEP_KPD_DEGREE),
        "classifier": {
            "hidden": list(settings.HEP_CLF_HIDDEN),
            "leaky_slope": settings.HEP_CLF_LEAKY_SLOPE,
            "max_epochs": settings.HEP_CLF_MAX_EPOCHS,
            "patience": settings.HEP_CLF_PATIENCE,
            "batch": settings.HEP_CLF_BATCH,
            "lr": settings.HEP_CLF_LR,
            "max_events": settings.HEP_CLF_MAX_EVENTS,
            "test_frac": settings.HEP_CLF_TEST_FRAC,
            "val_frac": settings.HEP_CLF_VAL_FRAC,
            "seed": clf_seed,
        },
    }
    return out
