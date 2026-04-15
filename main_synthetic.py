import time
import warnings
import numpy as np
import numpy.linalg as la
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd

from scipy.stats import t as student_t
from sklearn.linear_model import Lasso
from sklearn.metrics import roc_curve, auc
from sklearn.exceptions import ConvergenceWarning
from IPython.display import display
from tqdm import tqdm


def normalize_precision(Theta):
    d = np.sqrt(np.diag(Theta))
    d = np.clip(d, 1e-12, None)
    Dinv = np.diag(1.0 / d)
    return Dinv @ Theta @ Dinv


# ----------
# Common utils
# ----------
def empirical_covariance_np(X):
    return (X.T @ X) / X.shape[0]


def sample_gaussian(n, Sigma, rng):
    p = Sigma.shape[0]
    return rng.multivariate_normal(np.zeros(p), Sigma, size=n)


def standardize_matrix(X, mean=None, scale=None):
    X = np.asarray(X, dtype=float)
    if mean is None:
        mean = X.mean(axis=0)
    if scale is None:
        scale = X.std(axis=0, ddof=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return (X - mean) / scale, mean, scale


def nodewise_alpha_max(X):
    n = X.shape[0]
    S = (X.T @ X) / n
    iu = np.triu_indices_from(S, 1)
    return float(max(np.max(np.abs(S[iu])), 1e-8))


def upper_abs_scores_from_nodewise(B, iu):
    Babs = np.maximum(np.abs(B), np.abs(B.T))
    np.fill_diagonal(Babs, 0.0)
    return Babs[iu]


def nodewise_gaussian_nll(X, B, sigma2):
    X = np.asarray(X, dtype=float)
    B = np.asarray(B, dtype=float)
    sigma2 = np.clip(np.asarray(sigma2, dtype=float), 1e-8, None)
    resid = X - X @ B
    mse = np.mean(resid * resid, axis=0)
    return float(0.5 * np.sum(np.log(sigma2)) + 0.5 * np.sum(mse / sigma2))


# ----------
# SLOPE prox
# ----------
def pava_nondecreasing(y):
    n = len(y)
    av = []
    ww = []
    s_idx = []
    e_idx = []
    for i in range(n):
        av.append(float(y[i]))
        ww.append(1.0)
        s_idx.append(i)
        e_idx.append(i)
        while len(av) >= 2 and av[-2] > av[-1]:
            w_new = ww[-2] + ww[-1]
            a_new = (ww[-2] * av[-2] + ww[-1] * av[-1]) / w_new
            av[-2] = a_new
            ww[-2] = w_new
            e_idx[-2] = e_idx[-1]
            av.pop()
            ww.pop()
            s_idx.pop()
            e_idx.pop()
    x = np.empty(n, dtype=float)
    for a, s, e in zip(av, s_idx, e_idx):
        x[s : e + 1] = a
    return x


def prox_sorted_l1(v, lambdas):
    v = np.asarray(v, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)
    if v.size == 0:
        return v
    s = np.sign(v)
    a = np.abs(v)
    perm = np.argsort(-a)
    a_sorted = a[perm]
    y = a_sorted - lambdas
    u = pava_nondecreasing(y[::-1])[::-1]
    u = np.clip(u, 0.0, None)
    out = np.zeros_like(v)
    out[perm] = u
    return out * s


def slope_lambda_bh_regression(d, n, q=0.1):
    k = np.arange(1, d + 1, dtype=float)
    df = max(n - 2, 1)
    tq = student_t.ppf(1.0 - q * k / (2.0 * d), df=df)
    lam = tq / np.sqrt((n - 2) + tq**2)
    lam = np.maximum.accumulate(lam[::-1])[::-1]
    return lam


# ----------
# Nodewise solvers
# Objective for one node j:
#   min_beta  (1 / (2n)) ||y_j - X_{-j} beta||^2 + penalty(beta)
# ----------
def lasso_regression_cd(Z, y, alpha, max_iter=2000, tol=1e-4):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        reg = Lasso(alpha=float(alpha), fit_intercept=False, max_iter=max_iter, tol=tol)
        reg.fit(Z, y)
    beta = reg.coef_.astype(float, copy=True)
    resid = y - Z @ beta
    sigma2 = float(max(np.mean(resid * resid), 1e-8))
    return beta, sigma2, int(getattr(reg, "n_iter_", max_iter))


def slope_regression_fista(Z, y, lam_vec, max_iter=1000, tol=1e-5):
    n, d = Z.shape
    if d == 0:
        return np.zeros(0, dtype=float), 1e-8, 0

    L = float((la.norm(Z, 2) ** 2) / n)
    L = max(L, 1e-8)
    lam_vec = np.asarray(lam_vec, dtype=float)

    beta = np.zeros(d, dtype=float)
    z = beta.copy()
    t = 1.0

    for it in range(1, max_iter + 1):
        grad = Z.T @ (Z @ z - y) / n
        beta_new = prox_sorted_l1(z - grad / L, lam_vec / L)

        if la.norm(beta_new - beta) <= tol * max(1.0, la.norm(beta)):
            beta = beta_new
            break

        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = beta_new + ((t - 1.0) / t_new) * (beta_new - beta)
        beta = beta_new
        t = t_new

    resid = y - Z @ beta
    sigma2 = float(max(np.mean(resid * resid), 1e-8))
    return beta, sigma2, it


def slope_regression_admm(
    Z,
    y,
    lam_vec,
    rho=1.0,
    max_iter=2000,
    tol_abs=1e-4,
    tol_rel=1e-4,
    adaptive_rho=False,
    mu=10.0,
    tau_inc=2.0,
    tau_dec=2.0,
    rho_min=1e-6,
    rho_max=1e6,
):
    n, d = Z.shape
    if d == 0:
        return np.zeros(0, dtype=float), 1e-8, 0

    G = (Z.T @ Z) / n
    b = (Z.T @ y) / n
    lam_vec = np.asarray(lam_vec, dtype=float)

    beta = np.zeros(d, dtype=float)
    z = np.zeros(d, dtype=float)
    u = np.zeros(d, dtype=float)
    sqrt_d = np.sqrt(d)

    for it in range(1, max_iter + 1):
        A = G + rho * np.eye(d)
        rhs = b + rho * (z - u)
        beta = la.solve(A, rhs)

        z_old = z.copy()
        z = prox_sorted_l1(beta + u, lam_vec / rho)
        u = u + beta - z

        r_norm = la.norm(beta - z)
        s_norm = rho * la.norm(z - z_old)
        eps_pri = sqrt_d * tol_abs + tol_rel * max(la.norm(beta), la.norm(z))
        eps_dual = sqrt_d * tol_abs + tol_rel * la.norm(rho * u)

        if adaptive_rho:
            if r_norm > mu * s_norm:
                rho_new = min(rho * tau_inc, rho_max)
                if rho_new != rho:
                    u /= (rho_new / rho)
                    rho = rho_new
            elif s_norm > mu * r_norm:
                rho_new = max(rho / tau_dec, rho_min)
                if rho_new != rho:
                    u *= (rho / rho_new)
                    rho = rho_new

        if r_norm <= eps_pri and s_norm <= eps_dual:
            break

    resid = y - Z @ beta
    sigma2 = float(max(np.mean(resid * resid), 1e-8))
    return beta, sigma2, it


def l0_regression_admm(Z, y, lam0, rho=1.0, max_iter=2000, tol_abs=1e-4, tol_rel=1e-4):
    n, d = Z.shape
    if d == 0:
        return np.zeros(0, dtype=float), 1e-8, 0

    G = (Z.T @ Z) / n
    b = (Z.T @ y) / n

    beta = np.zeros(d, dtype=float)
    z = np.zeros(d, dtype=float)
    u = np.zeros(d, dtype=float)

    tau = np.sqrt(2.0 * lam0 / rho)
    sqrt_d = np.sqrt(d)

    for it in range(1, max_iter + 1):
        A = G + rho * np.eye(d)
        rhs = b + rho * (z - u)
        beta = la.solve(A, rhs)

        z_old = z.copy()
        w = beta + u
        z = np.where(np.abs(w) <= tau, 0.0, w)
        u = u + beta - z

        r_norm = la.norm(beta - z)
        s_norm = rho * la.norm(z - z_old)
        eps_pri = sqrt_d * tol_abs + tol_rel * max(la.norm(beta), la.norm(z))
        eps_dual = sqrt_d * tol_abs + tol_rel * la.norm(rho * u)

        if r_norm <= eps_pri and s_norm <= eps_dual:
            break

    resid = y - Z @ beta
    sigma2 = float(max(np.mean(resid * resid), 1e-8))
    return beta, sigma2, it


def fit_nodewise_lasso(X, alpha, max_iter=2000, tol=1e-4):
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    B = np.zeros((p, p), dtype=float)
    sigma2 = np.ones(p, dtype=float)
    node_iters = []

    for j in range(p):
        mask = np.arange(p) != j
        beta_j, sigma2_j, it_j = lasso_regression_cd(X[:, mask], X[:, j], alpha, max_iter=max_iter, tol=tol)
        B[mask, j] = beta_j
        sigma2[j] = sigma2_j
        node_iters.append(it_j)

    return B, sigma2, int(np.round(np.mean(node_iters)))


def fit_nodewise_slope_fista(X, lam_vec, max_iter=1000, tol=1e-5):
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    B = np.zeros((p, p), dtype=float)
    sigma2 = np.ones(p, dtype=float)
    node_iters = []
    lam_vec = np.asarray(lam_vec, dtype=float)

    for j in range(p):
        mask = np.arange(p) != j
        beta_j, sigma2_j, it_j = slope_regression_fista(X[:, mask], X[:, j], lam_vec, max_iter=max_iter, tol=tol)
        B[mask, j] = beta_j
        sigma2[j] = sigma2_j
        node_iters.append(it_j)

    return B, sigma2, int(np.round(np.mean(node_iters)))


def fit_nodewise_slope_admm(X, lam_vec, **kwargs):
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    B = np.zeros((p, p), dtype=float)
    sigma2 = np.ones(p, dtype=float)
    node_iters = []
    lam_vec = np.asarray(lam_vec, dtype=float)

    for j in range(p):
        mask = np.arange(p) != j
        beta_j, sigma2_j, it_j = slope_regression_admm(X[:, mask], X[:, j], lam_vec, **kwargs)
        B[mask, j] = beta_j
        sigma2[j] = sigma2_j
        node_iters.append(it_j)

    return B, sigma2, int(np.round(np.mean(node_iters)))


def fit_nodewise_l0_admm(X, lam0, **kwargs):
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    B = np.zeros((p, p), dtype=float)
    sigma2 = np.ones(p, dtype=float)
    node_iters = []

    for j in range(p):
        mask = np.arange(p) != j
        beta_j, sigma2_j, it_j = l0_regression_admm(X[:, mask], X[:, j], lam0, **kwargs)
        B[mask, j] = beta_j
        sigma2[j] = sigma2_j
        node_iters.append(it_j)

    return B, sigma2, int(np.round(np.mean(node_iters)))


def make_folds(n, K, rng):
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, K)
    out = []
    for k in range(K):
        val = folds[k]
        train = np.concatenate([folds[j] for j in range(K) if j != k])
        out.append((train, val))
    return out


# -----------------------
# Global settings
# -----------------------
p = 50
wmin, wmax = 2.0, 5.0
kappa = 1e-1

n_list = [2 * p, 5 * p, 8 * p, 10 * p]
n_trials_main = 50
n_trials_sens = 20

mean_fpr = np.linspace(0.0, 1.0, 200)
iu = np.triu_indices(p, 1)

methods_base = ["GLasso", "Gslope(Hybrid)", "Gslope(ADMM)", "L0(ADMM)"]
tuners = ["Fixed", "CV_NLL", "CV_AUC"]

q_gs = 0.1
rho = 1.0
max_iter_admm = 2000
tol_abs = 1e-4
tol_rel = 1e-4


K_cv = 3
alpha_ratio_grid = np.logspace(-2, 0, 9)
scale_grid = np.logspace(-2, 0.5, 8)

sens_mults = np.array([0.03, 0.1, 0.3, 1.0], dtype=float)

graph_kinds = ["BA", "ER", "WS", "RG"]
seed_map = {"BA": 404, "ER": 101, "WS": 202, "RG": 303}
seed_graph = 42


for graph_kind in graph_kinds:
    rng_graph = np.random.default_rng(seed_graph)

    if graph_kind == "BA":
        graph_title = "all - Barabasi-Albert graph"
        m_ba = 1
        G = nx.barabasi_albert_graph(n=p, m=m_ba, seed=seed_graph)
        alpha_glasso_base = 0.1

    elif graph_kind == "ER":
        graph_title = "all - Erdos-Renyi graph"
        G = nx.erdos_renyi_graph(n=p, p=0.1, seed=seed_graph)
        alpha_glasso_base = 0.1

    elif graph_kind == "WS":
        graph_title = "all - Watts-Strogatz graph"
        k_ws = min(10, p - 1)
        if k_ws % 2 == 1:
            k_ws -= 1
        G = nx.watts_strogatz_graph(n=p, k=k_ws, p=0.1, seed=seed_graph)
        alpha_glasso_base = 0.05

    elif graph_kind == "RG":
        graph_title = "all - Random geometric graph"
        G = nx.random_geometric_graph(n=p, radius=0.2, seed=seed_graph)
        alpha_glasso_base = 0.1

    else:
        raise ValueError("Unknown graph_kind")

    weights = rng_graph.uniform(wmin, wmax, size=G.number_of_edges())
    for (u, v), w in zip(G.edges(), weights):
        G[u][v]["weight"] = float(w)

    L = nx.laplacian_matrix(G, weight="weight").toarray().astype(float)
    Theta_true = L + kappa * np.eye(p, dtype=float)
    Sigma_true = la.inv(Theta_true)

    y_true = (normalize_precision(Theta_true)[iu] < 0.0).astype(int)
    if y_true.min() == y_true.max():
        raise RuntimeError(f"{graph_kind}: y_true has only one class; check graph generation.")

    results = {tuner: {} for tuner in tuners}
    tuned = {tuner: {} for tuner in tuners}

    alpha_ref_map = {}
    lam_bh_map = {}
    tau_base_map = {}

    print(f"\n==================== {graph_kind} ====================")

    for n in n_list:
        rng_pilot = np.random.default_rng(1000 + seed_map[graph_kind] + n)
        X_pilot = sample_gaussian(n, Sigma_true, rng_pilot)
        X_pilot = X_pilot - X_pilot.mean(axis=0, keepdims=True)
        X_pilot_std, pilot_mean, pilot_scale = standardize_matrix(X_pilot)
        S_pilot = empirical_covariance_np(X_pilot_std)

        # nodewise alpha_max on standardized variables
        alpha_ref = float(np.max(np.abs(S_pilot[iu])))
        alpha_ref = max(alpha_ref, 1e-6)
        alpha_grid = alpha_ref * alpha_ratio_grid

        # nodewise SLOPE sequence length is p-1 (one regression per node)
        lam_bh_full = slope_lambda_bh_regression(p - 1, n, q=q_gs)
        tau_base_full = float(lam_bh_full[0])

        alpha_ref_map[n] = alpha_ref
        lam_bh_map[n] = lam_bh_full.copy()
        tau_base_map[n] = tau_base_full

        tuned["Fixed"][n] = {
            "GLasso_alpha": float(alpha_glasso_base),
            "Gslope_Hybrid_scale": 1.0,
            "Gslope_ADMM_scale": 1.0,
            "L0_scale": 1.0,
        }

        tuned["CV_NLL"][n] = {}
        tuned["CV_AUC"][n] = {}

        folds = make_folds(n, K_cv, np.random.default_rng(999 + seed_map[graph_kind] + n))

        # -------------------------
        # GLasso tuning -> nodewise lasso (neighborhood selection)
        # -------------------------
        best_nll = np.inf
        best_auc = -np.inf
        best_alpha_nll = None
        best_alpha_auc = None

        for a in alpha_grid:
            total_nll = 0.0
            auc_list = []
            ok = True
            for tr, va in folds:
                Xtr = X_pilot[tr]
                Xva = X_pilot[va]
                Xtr_std, tr_mean, tr_scale = standardize_matrix(Xtr)
                Xva_std, _, _ = standardize_matrix(Xva, tr_mean, tr_scale)
                try:
                    B_tmp, sigma2_tmp, _ = fit_nodewise_lasso(Xtr_std, float(a), max_iter=500, tol=1e-3)
                    total_nll += len(va) * nodewise_gaussian_nll(Xva_std, B_tmp, sigma2_tmp)

                    score = upper_abs_scores_from_nodewise(B_tmp, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    auc_list.append(float(auc(fpr, tpr)))
                except Exception:
                    ok = False
                    break

            if ok:
                mean_nll = total_nll / n
                mean_auc = float(np.mean(auc_list))
                if mean_nll < best_nll:
                    best_nll = mean_nll
                    best_alpha_nll = float(a)
                if mean_auc > best_auc:
                    best_auc = mean_auc
                    best_alpha_auc = float(a)

        if best_alpha_nll is None or best_alpha_auc is None:
            raise RuntimeError(f"{graph_kind}|n={n}: nodewise GLasso tuning failed")

        tuned["CV_NLL"][n]["GLasso_alpha"] = best_alpha_nll
        tuned["CV_AUC"][n]["GLasso_alpha"] = best_alpha_auc

        # -------------------------
        # gSLOPE(Hybrid) tuning -> nodewise SLOPE solved by proximal-gradient/FISTA
        # -------------------------
        best_nll = np.inf
        best_auc = -np.inf
        best_scale_nll = None
        best_scale_auc = None

        for s in scale_grid:
            total_nll = 0.0
            auc_list = []
            ok = True
            for tr, va in folds:
                Xtr = X_pilot[tr]
                Xva = X_pilot[va]
                Xtr_std, tr_mean, tr_scale = standardize_matrix(Xtr)
                Xva_std, _, _ = standardize_matrix(Xva, tr_mean, tr_scale)
                lam_bh_tr = slope_lambda_bh_regression(p - 1, len(tr), q=q_gs)
                try:
                    B_tmp, sigma2_tmp, _ = fit_nodewise_slope_fista(
                        Xtr_std,
                        lam_vec=float(s) * lam_bh_tr,
                        max_iter=1000,
                        tol=1e-5,
                    )
                    total_nll += len(va) * nodewise_gaussian_nll(Xva_std, B_tmp, sigma2_tmp)

                    score = upper_abs_scores_from_nodewise(B_tmp, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    auc_list.append(float(auc(fpr, tpr)))
                except Exception:
                    ok = False
                    break

            if ok:
                mean_nll = total_nll / n
                mean_auc = float(np.mean(auc_list))
                if mean_nll < best_nll:
                    best_nll = mean_nll
                    best_scale_nll = float(s)
                if mean_auc > best_auc:
                    best_auc = mean_auc
                    best_scale_auc = float(s)

        if best_scale_nll is None or best_scale_auc is None:
            raise RuntimeError(f"{graph_kind}|n={n}: Gslope(Hybrid) nodewise tuning failed")

        tuned["CV_NLL"][n]["Gslope_Hybrid_scale"] = best_scale_nll
        tuned["CV_AUC"][n]["Gslope_Hybrid_scale"] = best_scale_auc

        # -------------------------
        # gSLOPE(ADMM) tuning -> nodewise SLOPE solved by ADMM
        # -------------------------
        best_nll = np.inf
        best_auc = -np.inf
        best_scale_nll = None
        best_scale_auc = None

        for s in scale_grid:
            total_nll = 0.0
            auc_list = []
            ok = True
            for tr, va in folds:
                Xtr = X_pilot[tr]
                Xva = X_pilot[va]
                Xtr_std, tr_mean, tr_scale = standardize_matrix(Xtr)
                Xva_std, _, _ = standardize_matrix(Xva, tr_mean, tr_scale)
                lam_bh_tr = slope_lambda_bh_regression(p - 1, len(tr), q=q_gs)
                try:
                    B_tmp, sigma2_tmp, _ = fit_nodewise_slope_admm(
                        Xtr_std,
                        lam_vec=float(s) * lam_bh_tr,
                        rho=rho,
                        max_iter=max_iter_admm,
                        tol_abs=tol_abs,
                        tol_rel=tol_rel,
                        adaptive_rho=True,
                    )
                    total_nll += len(va) * nodewise_gaussian_nll(Xva_std, B_tmp, sigma2_tmp)

                    score = upper_abs_scores_from_nodewise(B_tmp, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    auc_list.append(float(auc(fpr, tpr)))
                except Exception:
                    ok = False
                    break

            if ok:
                mean_nll = total_nll / n
                mean_auc = float(np.mean(auc_list))
                if mean_nll < best_nll:
                    best_nll = mean_nll
                    best_scale_nll = float(s)
                if mean_auc > best_auc:
                    best_auc = mean_auc
                    best_scale_auc = float(s)

        if best_scale_nll is None or best_scale_auc is None:
            raise RuntimeError(f"{graph_kind}|n={n}: Gslope(ADMM) nodewise tuning failed")

        tuned["CV_NLL"][n]["Gslope_ADMM_scale"] = best_scale_nll
        tuned["CV_AUC"][n]["Gslope_ADMM_scale"] = best_scale_auc

        # -------------------------
        # L0(ADMM) tuning -> nodewise L0-penalized regressions solved by ADMM
        # -------------------------
        best_nll = np.inf
        best_auc = -np.inf
        best_scale_nll = None
        best_scale_auc = None

        for s in scale_grid:
            total_nll = 0.0
            auc_list = []
            ok = True
            for tr, va in folds:
                Xtr = X_pilot[tr]
                Xva = X_pilot[va]
                Xtr_std, tr_mean, tr_scale = standardize_matrix(Xtr)
                Xva_std, _, _ = standardize_matrix(Xva, tr_mean, tr_scale)

                lam_bh_tr = slope_lambda_bh_regression(p - 1, len(tr), q=q_gs)
                tau_tr = float(lam_bh_tr[0])
                lam0 = 0.5 * rho * (float(s) * tau_tr) ** 2

                try:
                    B_tmp, sigma2_tmp, _ = fit_nodewise_l0_admm(
                        Xtr_std,
                        lam0=lam0,
                        rho=rho,
                        max_iter=max_iter_admm,
                        tol_abs=tol_abs,
                        tol_rel=tol_rel,
                    )
                    total_nll += len(va) * nodewise_gaussian_nll(Xva_std, B_tmp, sigma2_tmp)

                    score = upper_abs_scores_from_nodewise(B_tmp, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    auc_list.append(float(auc(fpr, tpr)))
                except Exception:
                    ok = False
                    break

            if ok:
                mean_nll = total_nll / n
                mean_auc = float(np.mean(auc_list))
                if mean_nll < best_nll:
                    best_nll = mean_nll
                    best_scale_nll = float(s)
                if mean_auc > best_auc:
                    best_auc = mean_auc
                    best_scale_auc = float(s)

        if best_scale_nll is None or best_scale_auc is None:
            raise RuntimeError(f"{graph_kind}|n={n}: L0(ADMM) nodewise tuning failed")

        tuned["CV_NLL"][n]["L0_scale"] = best_scale_nll
        tuned["CV_AUC"][n]["L0_scale"] = best_scale_auc

        print(
            f"[{graph_kind} | n={n}] tuned\n"
            f"  alpha_ref(≈nodewise alpha_max)={alpha_ref:.4g}\n"
            f"  Fixed  : GLasso={tuned['Fixed'][n]['GLasso_alpha']:.3g}, "
            f"Gs(H)={tuned['Fixed'][n]['Gslope_Hybrid_scale']:.3g}, "
            f"Gs(A)={tuned['Fixed'][n]['Gslope_ADMM_scale']:.3g}, "
            f"L0={tuned['Fixed'][n]['L0_scale']:.3g}\n"
            f"  CV_NLL : GLasso={tuned['CV_NLL'][n]['GLasso_alpha']:.3g}, "
            f"Gs(H)={tuned['CV_NLL'][n]['Gslope_Hybrid_scale']:.3g}, "
            f"Gs(A)={tuned['CV_NLL'][n]['Gslope_ADMM_scale']:.3g}, "
            f"L0={tuned['CV_NLL'][n]['L0_scale']:.3g}\n"
            f"  CV_AUC : GLasso={tuned['CV_AUC'][n]['GLasso_alpha']:.3g}, "
            f"Gs(H)={tuned['CV_AUC'][n]['Gslope_Hybrid_scale']:.3g}, "
            f"Gs(A)={tuned['CV_AUC'][n]['Gslope_ADMM_scale']:.3g}, "
            f"L0={tuned['CV_AUC'][n]['L0_scale']:.3g}"
        )

        for tuner in tuners:
            results[tuner][n] = {
                m: {"tprs": [], "aucs": [], "times": [], "iters": [], "fails": 0}
                for m in methods_base
            }

        pbar = tqdm(
            range(n_trials_main),
            desc=f"{graph_kind}|main|n={n}",
            dynamic_ncols=True,
            leave=False,
            mininterval=0.5,
        )

        for trial in pbar:
            rng = np.random.default_rng(2024 + 10_000 * n + 1_000_000 * seed_map[graph_kind] + trial)
            X = sample_gaussian(n, Sigma_true, rng)
            X = X - X.mean(axis=0, keepdims=True)
            X_std, _, _ = standardize_matrix(X)

            lam_bh = lam_bh_map[n]
            tau_base = tau_base_map[n]

            for tuner in tuners:
                # GLasso -> nodewise lasso
                try:
                    alpha = float(tuned[tuner][n]["GLasso_alpha"])
                    t0 = time.perf_counter()
                    B_hat, sigma2_hat, _ = fit_nodewise_lasso(X_std, alpha=alpha, max_iter=500, tol=1e-3)
                    t1 = time.perf_counter()
                    score = upper_abs_scores_from_nodewise(B_hat, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    results[tuner][n]["GLasso"]["tprs"].append(np.interp(mean_fpr, fpr, tpr))
                    results[tuner][n]["GLasso"]["aucs"].append(float(auc(fpr, tpr)))
                    results[tuner][n]["GLasso"]["times"].append(t1 - t0)
                except Exception:
                    results[tuner][n]["GLasso"]["fails"] += 1

                # Gslope(Hybrid) -> nodewise SLOPE (proximal-gradient/FISTA)
                try:
                    scale = float(tuned[tuner][n]["Gslope_Hybrid_scale"])
                    t0 = time.perf_counter()
                    B_hat, sigma2_hat, iters = fit_nodewise_slope_fista(
                        X_std,
                        lam_vec=scale * lam_bh,
                        max_iter=1000,
                        tol=1e-5,
                    )
                    t1 = time.perf_counter()
                    score = upper_abs_scores_from_nodewise(B_hat, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    results[tuner][n]["Gslope(Hybrid)"]["tprs"].append(np.interp(mean_fpr, fpr, tpr))
                    results[tuner][n]["Gslope(Hybrid)"]["aucs"].append(float(auc(fpr, tpr)))
                    results[tuner][n]["Gslope(Hybrid)"]["times"].append(t1 - t0)
                    results[tuner][n]["Gslope(Hybrid)"]["iters"].append(int(iters))
                except Exception:
                    results[tuner][n]["Gslope(Hybrid)"]["fails"] += 1

                # Gslope(ADMM) -> nodewise SLOPE (ADMM)
                try:
                    scale = float(tuned[tuner][n]["Gslope_ADMM_scale"])
                    t0 = time.perf_counter()
                    B_hat, sigma2_hat, iters = fit_nodewise_slope_admm(
                        X_std,
                        lam_vec=scale * lam_bh,
                        rho=rho,
                        max_iter=max_iter_admm,
                        tol_abs=tol_abs,
                        tol_rel=tol_rel,
                        adaptive_rho=True,
                    )
                    t1 = time.perf_counter()
                    score = upper_abs_scores_from_nodewise(B_hat, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    results[tuner][n]["Gslope(ADMM)"]["tprs"].append(np.interp(mean_fpr, fpr, tpr))
                    results[tuner][n]["Gslope(ADMM)"]["aucs"].append(float(auc(fpr, tpr)))
                    results[tuner][n]["Gslope(ADMM)"]["times"].append(t1 - t0)
                    results[tuner][n]["Gslope(ADMM)"]["iters"].append(int(iters))
                except Exception:
                    results[tuner][n]["Gslope(ADMM)"]["fails"] += 1

                # L0(ADMM) -> nodewise L0 regressions (ADMM)
                try:
                    scale = float(tuned[tuner][n]["L0_scale"])
                    lam0 = 0.5 * rho * (scale * tau_base) ** 2
                    t0 = time.perf_counter()
                    B_hat, sigma2_hat, iters = fit_nodewise_l0_admm(
                        X_std,
                        lam0=lam0,
                        rho=rho,
                        max_iter=max_iter_admm,
                        tol_abs=tol_abs,
                        tol_rel=tol_rel,
                    )
                    t1 = time.perf_counter()
                    score = upper_abs_scores_from_nodewise(B_hat, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    results[tuner][n]["L0(ADMM)"]["tprs"].append(np.interp(mean_fpr, fpr, tpr))
                    results[tuner][n]["L0(ADMM)"]["aucs"].append(float(auc(fpr, tpr)))
                    results[tuner][n]["L0(ADMM)"]["times"].append(t1 - t0)
                    results[tuner][n]["L0(ADMM)"]["iters"].append(int(iters))
                except Exception:
                    results[tuner][n]["L0(ADMM)"]["fails"] += 1

    # -------------------------
    # Main comparison plots
    # -------------------------
    for tuner in tuners:
        fig, axes = plt.subplots(2, len(n_list), figsize=(5 * len(n_list), 9))

        for col, n in enumerate(n_list):
            ax = axes[0, col]
            for name in methods_base:
                aucs_arr = np.array(results[tuner][n][name]["aucs"], dtype=float)
                tprs_list = results[tuner][n][name]["tprs"]
                if aucs_arr.size == 0 or len(tprs_list) == 0:
                    continue
                tprs_arr = np.array(tprs_list, dtype=float)
                mean_tpr = tprs_arr.mean(axis=0)
                mean_tpr[0] = 0.0
                mean_tpr[-1] = 1.0
                mean_auc = float(np.mean(aucs_arr))
                std_auc = float(np.std(aucs_arr))
                ax.plot(mean_fpr, mean_tpr, lw=2, label=f"{name} (AUC={mean_auc:.2f}±{std_auc:.4f})")

            ax.plot([0, 1], [0, 1], linestyle="--", lw=1, color="k")
            ax.set_title(f"{graph_title} | {tuner} | n={n}={n//p}p")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend(fontsize=8, loc="lower right")

        for col, n in enumerate(n_list):
            ax = axes[1, col]
            names, means, stds = [], [], []
            for name in methods_base:
                ts = np.array(results[tuner][n][name]["times"], dtype=float)
                if ts.size == 0:
                    continue
                names.append(name)
                means.append(float(np.mean(ts)))
                stds.append(float(np.std(ts)))
            x = np.arange(len(names))
            ax.bar(x, means, yerr=stds, capsize=3)
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=30, ha="right")
            ax.set_ylabel("wall time (s)")
            ax.set_title(f"Runtime | {graph_title} | {tuner} | n={n}")

        plt.tight_layout()
        plt.show()

    rows = []
    for tuner in tuners:
        for n in n_list:
            for name in methods_base:
                aucs_arr = np.array(results[tuner][n][name]["aucs"], dtype=float)
                ts_arr = np.array(results[tuner][n][name]["times"], dtype=float)
                rows.append(
                    {
                        "graph": graph_kind,
                        "tuner": tuner,
                        "n": n,
                        "method": name,
                        "AUC_mean": float(np.mean(aucs_arr)) if aucs_arr.size else np.nan,
                        "AUC_std": float(np.std(aucs_arr)) if aucs_arr.size else np.nan,
                        "time_mean(s)": float(np.mean(ts_arr)) if ts_arr.size else np.nan,
                        "time_std(s)": float(np.std(ts_arr)) if ts_arr.size else np.nan,
                        "success": int(aucs_arr.size),
                        "fails": int(results[tuner][n][name]["fails"]),
                    }
                )
    df_main = pd.DataFrame(rows).sort_values(["tuner", "n", "AUC_mean"], ascending=[True, True, False])
    display(df_main)

    # -------------------------
    # Sensitivity analysis (light trials + thick mean)
    # -------------------------
    sens_results = {
        n: {
            method: {s: {"tprs": [], "aucs": []} for s in sens_mults}
            for method in methods_base
        }
        for n in n_list
    }

    for n in n_list:
        alpha_ref = alpha_ref_map[n]
        lam_bh = lam_bh_map[n]
        tau_base = tau_base_map[n]

        pbar = tqdm(
            range(n_trials_sens),
            desc=f"{graph_kind}|sens|n={n}",
            dynamic_ncols=True,
            leave=False,
            mininterval=0.5,
        )

        for trial in pbar:
            rng = np.random.default_rng(3030 + 10_000 * n + 1_000_000 * seed_map[graph_kind] + trial)
            X = sample_gaussian(n, Sigma_true, rng)
            X = X - X.mean(axis=0, keepdims=True)
            X_std, _, _ = standardize_matrix(X)

            for s in sens_mults:
                # GLasso -> nodewise lasso
                try:
                    alpha = float(s) * alpha_ref
                    B_hat, sigma2_hat, _ = fit_nodewise_lasso(X_std, alpha=alpha, max_iter=500, tol=1e-3)
                    score = upper_abs_scores_from_nodewise(B_hat, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    sens_results[n]["GLasso"][s]["tprs"].append(np.interp(mean_fpr, fpr, tpr))
                    sens_results[n]["GLasso"][s]["aucs"].append(float(auc(fpr, tpr)))
                except Exception:
                    pass

                # Gslope(Hybrid) -> nodewise SLOPE PGD/FISTA
                try:
                    B_hat, sigma2_hat, _ = fit_nodewise_slope_fista(
                        X_std,
                        lam_vec=float(s) * lam_bh,
                        max_iter=1000,
                        tol=1e-5,
                    )
                    score = upper_abs_scores_from_nodewise(B_hat, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    sens_results[n]["Gslope(Hybrid)"][s]["tprs"].append(np.interp(mean_fpr, fpr, tpr))
                    sens_results[n]["Gslope(Hybrid)"][s]["aucs"].append(float(auc(fpr, tpr)))
                except Exception:
                    pass

                # Gslope(ADMM) -> nodewise SLOPE ADMM
                try:
                    B_hat, sigma2_hat, _ = fit_nodewise_slope_admm(
                        X_std,
                        lam_vec=float(s) * lam_bh,
                        rho=rho,
                        max_iter=max_iter_admm,
                        tol_abs=tol_abs,
                        tol_rel=tol_rel,
                        adaptive_rho=True,
                    )
                    score = upper_abs_scores_from_nodewise(B_hat, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    sens_results[n]["Gslope(ADMM)"][s]["tprs"].append(np.interp(mean_fpr, fpr, tpr))
                    sens_results[n]["Gslope(ADMM)"][s]["aucs"].append(float(auc(fpr, tpr)))
                except Exception:
                    pass

                # L0(ADMM) -> nodewise L0 ADMM
                try:
                    lam0 = 0.5 * rho * (float(s) * tau_base) ** 2
                    B_hat, sigma2_hat, _ = fit_nodewise_l0_admm(
                        X_std,
                        lam0=lam0,
                        rho=rho,
                        max_iter=max_iter_admm,
                        tol_abs=tol_abs,
                        tol_rel=tol_rel,
                    )
                    score = upper_abs_scores_from_nodewise(B_hat, iu)
                    fpr, tpr, _ = roc_curve(y_true, score)
                    sens_results[n]["L0(ADMM)"][s]["tprs"].append(np.interp(mean_fpr, fpr, tpr))
                    sens_results[n]["L0(ADMM)"][s]["aucs"].append(float(auc(fpr, tpr)))
                except Exception:
                    pass

    fig, axes = plt.subplots(len(methods_base), len(n_list), figsize=(5 * len(n_list), 3.8 * len(methods_base)))
    if len(methods_base) == 1:
        axes = np.array([axes])

    for row, method in enumerate(methods_base):
        for col, n in enumerate(n_list):
            ax = axes[row, col] if axes.ndim > 1 else axes[row]
            ax.plot([0, 1], [0, 1], linestyle="--", lw=1, color="k")

            for s in sens_mults:
                aucs_arr = np.array(sens_results[n][method][s]["aucs"], dtype=float)
                tprs_list = sens_results[n][method][s]["tprs"]
                if aucs_arr.size == 0 or len(tprs_list) == 0:
                    continue

                tprs_arr = np.array(tprs_list, dtype=float)
                mean_tpr = tprs_arr.mean(axis=0)
                mean_tpr[0] = 0.0
                mean_tpr[-1] = 1.0

                if method == "GLasso":
                    label = f"alpha/alpha_max={s:g} (AUC={np.mean(aucs_arr):.2f}±{np.std(aucs_arr):.3f})"
                else:
                    label = f"scale={s:g} (AUC={np.mean(aucs_arr):.2f}±{np.std(aucs_arr):.3f})"

                mean_line = ax.plot(mean_fpr, mean_tpr, lw=2.6, label=label, zorder=3)[0]
                color = mean_line.get_color()

                for tpr_curve in tprs_arr:
                    ax.plot(mean_fpr, tpr_curve, lw=0.8, alpha=0.10, color=color, zorder=1)

            ax.set_title(f"{graph_title} | {method} | n={n}={n//p}p")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend(fontsize=7, loc="lower right")

    plt.tight_layout()
    plt.show()
