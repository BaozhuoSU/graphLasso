import numpy as np
import numpy.linalg as la
import math
import time

from sklearn.metrics import roc_curve, auc
from sklearn.covariance import empirical_covariance
from scipy.stats import t as student_t


def normalize_precision(Theta):
    Theta = 0.5 * (Theta + Theta.T)
    d = np.clip(np.diag(Theta), 1e-12, None)
    s = 1.0 / np.sqrt(d)
    D = np.diag(s)
    return D @ Theta @ D


def upper_abs_scores_from_precision(Theta, iu):
    Th = normalize_precision(Theta)
    return np.abs(Th[iu]).astype(float)


def sample_student_t(n, Sigma, nu, rng):
    p = Sigma.shape[0]
    Z = rng.multivariate_normal(mean=np.zeros(p), cov=Sigma, size=n).astype(float)
    u = rng.chisquare(df=nu, size=n).astype(float)
    X = Z / np.sqrt(u / nu)[:, None]
    return X


def pava_decreasing(w):
    w = np.asarray(w, dtype=float)
    n = w.size
    sums = []
    counts = []
    starts = []
    ends = []
    for i in range(n):
        sums.append(w[i])
        counts.append(1)
        starts.append(i)
        ends.append(i)
        while len(sums) >= 2:
            avg_prev = sums[-2] / counts[-2]
            avg_last = sums[-1] / counts[-1]
            if avg_prev >= avg_last:
                break
            sums[-2] += sums[-1]
            counts[-2] += counts[-1]
            ends[-2] = ends[-1]
            sums.pop()
            counts.pop()
            starts.pop()
            ends.pop()
    out = np.empty(n, dtype=float)
    for s, c, st, en in zip(sums, counts, starts, ends):
        out[st : en + 1] = s / c
    out = np.maximum(out, 0.0)
    return out


def prox_sorted_l1(v, lam):
    v = np.asarray(v, dtype=float)
    lam = np.asarray(lam, dtype=float)
    abs_v = np.abs(v)
    order = np.argsort(-abs_v)
    abs_sorted = abs_v[order]
    w = abs_sorted - lam
    z = pava_decreasing(w)
    x = np.zeros_like(v)
    x[order] = z * np.sign(v[order])
    return x


def gslope_lambda_bh(p, n, q=0.1):
    m = p * (p - 1) // 2
    k = np.arange(1, m + 1)
    tq = student_t.ppf(1 - (q * k) / (2 * m), df=max(n - 2, 1))
    lam = tq / np.sqrt((max(n - 2, 1)) + tq**2)
    lam = np.maximum.accumulate(lam[::-1])[::-1]
    lam = np.maximum(lam, 0.0)
    return lam


def gslope_admm(S, lam, rho=1.0, max_iter=2000, tol_abs=1e-4, tol_rel=1e-4):
    S = np.asarray(S, dtype=float)
    p = S.shape[0]
    iu = np.triu_indices(p, 1)
    m = len(iu[0])
    lam = np.asarray(lam, dtype=float)
    if lam.shape[0] != m:
        raise ValueError(f"lam length mismatch: expected {m}, got {lam.shape[0]}")

    Theta = np.eye(p)
    Z = np.eye(p)
    U = np.zeros((p, p))

    for it in range(max_iter):
        W = rho * (Z - U) - S
        W = 0.5 * (W + W.T)
        d, Q = la.eigh(W)
        theta_eigs = (d + np.sqrt(d * d + 4.0 * rho)) / (2.0 * rho)
        Theta_new = (Q * theta_eigs) @ Q.T

        V = Theta_new + U
        V = 0.5 * (V + V.T)
        z = np.array(V[iu], copy=True)
        z_prox = prox_sorted_l1(z, lam / rho)
        Z_new = V.copy()
        Z_new[iu] = z_prox
        Z_new[(iu[1], iu[0])] = z_prox

        U_new = U + Theta_new - Z_new

        r_norm = la.norm(Theta_new - Z_new, "fro")
        s_norm = la.norm(rho * (Z_new - Z), "fro")
        eps_pri = math.sqrt(p * p) * tol_abs + tol_rel * max(
            la.norm(Theta_new, "fro"), la.norm(Z_new, "fro")
        )
        eps_dual = math.sqrt(p * p) * tol_abs + tol_rel * la.norm(rho * U_new, "fro")

        Theta, Z, U = Theta_new, Z_new, U_new
        if r_norm <= eps_pri and s_norm <= eps_dual:
            break

    Theta = 0.5 * (Theta + Theta.T)
    return Theta, (it + 1)


def nodewise_slope_precision(X, alpha=1.0, q=0.1, solver="hybrid", max_iter=5000, tol=1e-4):
    from sortedl1 import Slope

    X = np.asarray(X, dtype=float)
    n, p = X.shape

    Xc = X - X.mean(axis=0, keepdims=True)
    std = Xc.std(axis=0, ddof=1)
    std = np.clip(std, 1e-12, None)
    Xs = Xc / std

    Theta = np.zeros((p, p), dtype=float)
    for j in range(p):
        y = np.array(Xs[:, j], dtype=float, order="C", copy=True)
        if j == 0:
            A = Xs[:, 1:]
        elif j == p - 1:
            A = Xs[:, :-1]
        else:
            A = np.concatenate([Xs[:, :j], Xs[:, j + 1 :]], axis=1)
        A = np.array(A, dtype=float, order="F", copy=True)

        model = Slope(
            alpha=float(alpha),
            lam=None,
            lambda_type="bh",
            q=float(q),
            fit_intercept=False,
            solver=str(solver),
            max_iter=int(max_iter),
            tol=float(tol),
            loss="quadratic",
            scaling="none",
            centering="none",
        )
        model.fit(A, y)
        beta = np.array(model.coef_, dtype=float, order="C", copy=True)

        r = y - (A @ beta)
        sigma2 = (r @ r) / float(n) + 1e-12

        Theta[j, j] = 1.0 / sigma2
        idx = np.r_[0:j, j + 1 : p]
        Theta[idx, j] = -beta / sigma2

    Theta = 0.5 * (Theta + Theta.T)
    return Theta




import numpy as np

def prox_sorted_l1(v, lambdas):
    v = np.asarray(v, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)
    n = v.size
    if lambdas.size != n:
        raise ValueError("lambdas size mismatch")
    if n == 0:
        return v.copy()

    abs_v = np.abs(v)
    order = np.argsort(-abs_v)
    abs_sorted = abs_v[order]
    s = abs_sorted - lambdas

    y = s[::-1]
    vals, wts = [], []
    for yi in y:
        vals.append(float(yi))
        wts.append(1)
        while len(vals) >= 2 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vavg = (wts[-2] * vals[-2] + wts[-1] * vals[-1]) / w
            vals[-2], wts[-2] = vavg, w
            vals.pop(); wts.pop()

    y_proj = np.empty_like(y)
    idx = 0
    for vavg, w in zip(vals, wts):
        y_proj[idx:idx + w] = vavg
        idx += w
    y_proj = np.maximum(y_proj, 0.0)

    z_sorted = y_proj[::-1]
    out_abs = np.empty_like(abs_v)
    out_abs[order] = z_sorted
    return np.sign(v) * out_abs


def gslope_admm(S, lambdas, rho=1.0, max_iter=2000, tol_abs=1e-4, tol_rel=1e-4):
    S = np.asarray(S, dtype=float)
    S = 0.5 * (S + S.T)
    p = S.shape[0]
    m = p * (p - 1) // 2

    lambdas = np.asarray(lambdas, dtype=float)
    if lambdas.size != m:
        raise ValueError("lambda size mismatch")

    iu = np.triu_indices(p, k=1)
    Theta = np.eye(p)
    Y = np.eye(p)
    Z = np.zeros((p, p))

    for _ in range(max_iter):
        S_tilde = -Z + Y - (1.0 / rho) * S
        w, Q = np.linalg.eigh(S_tilde)
        d = 0.5 * (w + np.sqrt(w * w + 4.0 / rho))
        Theta = (Q * d) @ Q.T
        Theta = 0.5 * (Theta + Theta.T)

        V = Theta + Z
        v = V[iu]

        y = prox_sorted_l1(v, lambdas / (2.0 * rho))

        Y_new = V.copy()
        Y_new[iu] = y
        Y_new[(iu[1], iu[0])] = y
        np.fill_diagonal(Y_new, np.diag(V))
        Y_new = 0.5 * (Y_new + Y_new.T)

        Z = Z + Theta - Y_new
        Z = 0.5 * (Z + Z.T)

        r = np.linalg.norm(Theta - Y_new, ord="fro")
        s = rho * np.linalg.norm(Y_new - Y, ord="fro")

        eps_pri = np.sqrt(p * p) * tol_abs + tol_rel * max(
            np.linalg.norm(Theta, "fro"),
            np.linalg.norm(Y_new, "fro"),
        )
        eps_dual = np.sqrt(p * p) * tol_abs + tol_rel * np.linalg.norm(rho * Z, "fro")

        Y = Y_new
        if r <= eps_pri and s <= eps_dual:
            break

    return Theta

def sample_gaussian(n, Sigma, rng):
    p = Sigma.shape[0]
    return rng.multivariate_normal(np.zeros(p), Sigma, size=n)





import os
import numpy as np
from joblib import Parallel, delayed

def _l0_one_node(j, Xs, lmbd, beta_l2):
    from el0ps.datafit import Leastsquares
    from el0ps.penalty import L2norm
    from el0ps.solver import BnbSolver

    n, p = Xs.shape

    y = np.array(Xs[:, j], dtype=np.float64, order="C", copy=True)

    if j == 0:
        A = Xs[:, 1:]
        idx = np.arange(1, p)
    elif j == p - 1:
        A = Xs[:, :-1]
        idx = np.arange(0, p - 1)
    else:
        A = np.concatenate([Xs[:, :j], Xs[:, j + 1 :]], axis=1)
        idx = np.r_[0:j, j + 1 : p]

    A = np.array(A, dtype=np.float64, order="C", copy=True)

    solver = BnbSolver()
    penalty = L2norm(beta=float(beta_l2))
    datafit = Leastsquares(y)

    res = solver.solve(datafit, penalty, A, float(lmbd))
    beta = np.array(res.x, dtype=np.float64, order="C", copy=True)

    r = y - A @ beta
    sigma2 = float((r @ r) / n) + 1e-12

    return j, idx, beta, sigma2


def l0_nodewise_precision_el0ps(X, lmbd=2.0, beta_l2=1e-6, n_jobs=None):
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape

    Xc = X - X.mean(axis=0, keepdims=True)
    s = Xc.std(axis=0, ddof=1, keepdims=True)
    s = np.clip(s, 1e-12, None)
    Xs = np.array(Xc / s, dtype=np.float64, order="C", copy=True)

    if n_jobs is None:
        n_jobs = min(p, os.cpu_count() or 1)

    out = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        batch_size=1
    )(delayed(_l0_one_node)(j, Xs, lmbd, beta_l2) for j in range(p))

    Theta = np.zeros((p, p), dtype=np.float64)
    for j, idx, beta, sigma2 in out:
        Theta[j, j] = 1.0 / sigma2
        Theta[idx, j] = -beta / sigma2

    Theta = 0.5 * (Theta + Theta.T)
    return Theta



import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np

def normalize_precision(Theta):
    d = np.sqrt(np.diag(Theta))
    d = np.clip(d, 1e-12, None)
    Dinv = np.diag(1.0 / d)
    return Dinv @ Theta @ Dinv

def upper_abs_scores_from_precision(Theta, iu):
    Theta_n = normalize_precision(Theta)
    s = np.abs(Theta_n[iu])
    if not np.all(np.isfinite(s)):
        raise ValueError("y_score has NaN/Inf")
    return s

def empirical_covariance_np(X, assume_centered=True):
    if not assume_centered:
        X = X - X.mean(axis=0, keepdims=True)
    return (X.T @ X) / X.shape[0]

def sample_student_t(n, Sigma, nu, rng):
    p = Sigma.shape[0]
    Z = rng.multivariate_normal(np.zeros(p), Sigma, size=n)
    g = rng.chisquare(df=nu, size=n)
    return Z / np.sqrt(g / nu)[:, None]

def _extract_theta(out):
    if isinstance(out, np.ndarray):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, np.ndarray) and item.ndim == 2 and item.shape[0] == item.shape[1]:
                return item
        if isinstance(out[0], np.ndarray):
            return out[0]
    raise TypeError(f"Cannot extract Theta from type={type(out)}")

def _extract_iters(out):
    if isinstance(out, (tuple, list)):
        for item in reversed(out):
            if isinstance(item, (int, np.integer)):
                return int(item)
    return None
