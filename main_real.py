import os
import re
import numpy as np
import numpy.linalg as la
import pandas as pd
import networkx as nx
import networkx.algorithms.community as nx_comm
import matplotlib.pyplot as plt
import pyreadr

from scipy.stats import t as student_t
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import empirical_covariance
from pyvis.network import Network
from IPython.display import display, HTML


# =========================
# Data
# =========================
def load_sp500_data(
    sectors_name_num,
    stock_blacklist,
    price_df=None,
    sector_df=None,
    window_index=3,
    verbose=False,
):
    if price_df is None:
        result = pyreadr.read_r("./data/sp500_data.rds")
        price_df = result[None]

    if sector_df is None:
        sector_df = pd.read_csv("./data/sp500_sectors.csv")

    sp500_sector = sector_df[sector_df["Symbol"].isin(price_df.columns)].copy()
    sp500_sector = sp500_sector[~sp500_sector["Symbol"].isin(stock_blacklist)].copy()

    Nday = 200

    selected_stocks = []
    for sector, num in sectors_name_num.items():
        stocks_in_sector = sp500_sector.loc[
            sp500_sector["GICS.Sector"] == sector, "Symbol"
        ].tolist()

        if len(stocks_in_sector) < num:
            raise ValueError(
                f"Sector '{sector}' has only {len(stocks_in_sector)} stocks available, "
                f"but num={num} was requested."
            )

        selected_stocks.extend(stocks_in_sector[:num])

    start = window_index * Nday
    stop = start + Nday + 1
    stock_prices = price_df.iloc[start:stop][selected_stocks].copy()

    log_returns = np.log(stock_prices).diff().dropna()
    X_raw = log_returns.to_numpy()

    X_std = StandardScaler(with_mean=True, with_std=True).fit_transform(X_raw)
    S = empirical_covariance(X_std)

    dict_names = {i: name for i, name in enumerate(stock_prices.columns)}

    dict_labels = {}
    for i, stock in dict_names.items():
        sector = sp500_sector.loc[
            sp500_sector["Symbol"] == stock, "GICS.Sector"
        ].values[0]
        dict_labels[i] = sector

    sector_to_id = {sector: idx for idx, sector in enumerate(sectors_name_num.keys())}
    true_label = [sector_to_id[dict_labels[i]] for i in range(len(dict_names))]

    p = len(selected_stocks)

    if verbose:
        print(f"Nday={Nday}, p={p}, X shape={X_std.shape}, S shape={S.shape}")

    return Nday, p, stock_prices, X_std, S, dict_names, dict_labels, true_label


# =========================
# ADMM helpers
# =========================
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
        x[s:e + 1] = a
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


def gslope_lambda_bh(p, n, q=0.1):
    m = p * (p - 1) // 2
    k = np.arange(1, m + 1, dtype=float)
    df = max(n - 2, 1)
    tq = student_t.ppf(1.0 - q * k / (2.0 * m), df=df)
    lam = tq / np.sqrt((n - 2) + tq**2)
    lam = np.maximum.accumulate(lam[::-1])[::-1]
    return lam


def theta_update_logdet(S, Z, U, rho):
    A = rho * (Z - U) - S
    d, Q = la.eigh(A)
    t = (d + np.sqrt(d * d + 4.0 * rho)) / (2.0 * rho)
    Theta = (Q * t) @ Q.T
    return 0.5 * (Theta + Theta.T)


def soft_threshold(v, tau):
    return np.sign(v) * np.maximum(np.abs(v) - tau, 0.0)


# =========================
# Unified ADMM
# =========================
def penalized_logdet_admm(
    S,
    prox_offdiag,
    rho=1.0,
    max_iter=2000,
    tol_abs=1e-4,
    tol_rel=1e-4,
    adaptive_rho=False,
    return_Z=False,
):
    p = S.shape[0]
    iu = np.triu_indices(p, 1)

    Theta = np.eye(p, dtype=float)
    Z = np.eye(p, dtype=float)
    U = np.zeros((p, p), dtype=float)

    sqrt_dim = np.sqrt(p * p)
    converged = False

    for it in range(1, max_iter + 1):
        Theta = theta_update_logdet(S, Z, U, rho)

        Z_old = Z.copy()
        W = Theta + U

        w = W[iu]
        z = prox_offdiag(w, rho)

        Z = np.zeros_like(W)
        Z[iu] = z
        Z[(iu[1], iu[0])] = z
        np.fill_diagonal(Z, np.diag(W))

        U = U + Theta - Z

        r_norm = la.norm(Theta - Z, ord="fro")
        s_norm = rho * la.norm(Z - Z_old, ord="fro")
        eps_pri = sqrt_dim * tol_abs + tol_rel * max(la.norm(Theta, ord="fro"), la.norm(Z, ord="fro"))
        eps_dual = sqrt_dim * tol_abs + tol_rel * la.norm(rho * U, ord="fro")

        if r_norm <= eps_pri and s_norm <= eps_dual:
            converged = True
            break

    stats = {
        "iters": int(it),
        "converged": bool(converged),
    }

    if return_Z:
        return Theta, Z.copy(), stats
    return Theta, stats


def glasso_admm(
    S,
    lam,
    rho=1.0,
    max_iter=2000,
    tol_abs=1e-4,
    tol_rel=1e-4,
    return_Z=False,
):
    lam = float(lam)

    def prox_offdiag(w, rho_curr):
        return soft_threshold(w, lam / rho_curr)

    return penalized_logdet_admm(
        S=S,
        prox_offdiag=prox_offdiag,
        rho=rho,
        max_iter=max_iter,
        tol_abs=tol_abs,
        tol_rel=tol_rel,
        adaptive_rho=False,
        return_Z=return_Z,
    )


def gslope_admm(
    S,
    lam_vec,
    rho=1.0,
    max_iter=2000,
    tol_abs=1e-4,
    tol_rel=1e-4,
    adaptive_rho=False,
    return_Z=False,
):
    lam_vec = np.asarray(lam_vec, dtype=float)

    def prox_offdiag(w, rho_curr):
        return prox_sorted_l1(w, lam_vec / rho_curr)

    return penalized_logdet_admm(
        S=S,
        prox_offdiag=prox_offdiag,
        rho=rho,
        max_iter=max_iter,
        tol_abs=tol_abs,
        tol_rel=tol_rel,
        adaptive_rho=adaptive_rho,
        return_Z=return_Z,
    )


def l0_glasso_admm(
    S,
    lam0,
    rho=1.0,
    max_iter=2000,
    tol_abs=1e-4,
    tol_rel=1e-4,
    return_Z=False,
):
    lam0 = float(lam0)

    def prox_offdiag(w, rho_curr):
        tau = np.sqrt(2.0 * lam0 / rho_curr)
        return np.where(np.abs(w) <= tau, 0.0, w)

    return penalized_logdet_admm(
        S=S,
        prox_offdiag=prox_offdiag,
        rho=rho,
        max_iter=max_iter,
        tol_abs=tol_abs,
        tol_rel=tol_rel,
        adaptive_rho=False,
        return_Z=return_Z,
    )


# =========================
# Metrics and graph construction
# =========================
def labels_to_true_adjacency(true_label):
    y = np.asarray(true_label)
    A = (y[:, None] == y[None, :]).astype(float)
    np.fill_diagonal(A, 0.0)
    return A


def positive_adjacency_and_support_from_theta_z(
    Theta,
    Z,
    eps_support=1e-12,
):
    d = np.clip(np.diag(Theta), 1e-12, None)
    C = -Theta / np.sqrt(np.outer(d, d))
    np.fill_diagonal(C, 0.0)

    pos_mask = C > 0.0
    z_mask = np.abs(Z) > eps_support

    support = (pos_mask & z_mask).astype(float)
    np.fill_diagonal(support, 0.0)

    A_pos = np.maximum(C, 0.0) * support
    return A_pos, support, C


def fscore_from_support(S_hat, A_true):
    iu = np.triu_indices_from(S_hat, k=1)
    y_hat = (S_hat[iu] > 0).astype(int)
    y_true = (A_true[iu] > 0).astype(int)

    tp = np.sum((y_hat == 1) & (y_true == 1))
    fp = np.sum((y_hat == 1) & (y_true == 0))
    fn = np.sum((y_hat == 0) & (y_true == 1))

    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return 2.0 * tp / denom


def modularity_from_adjacency(A_hat):
    G = nx.from_numpy_array(A_hat)
    if G.number_of_edges() == 0:
        return 0.0
    comms = list(nx_comm.greedy_modularity_communities(G, weight="weight"))
    return float(nx_comm.modularity(G, comms, weight="weight"))


# =========================
# Solver wrapper
# =========================
def estimate_precision_real(
    method_name,
    S,
    n_obs,
    p,
    lam_scalar,
    q_gs=0.1,
    rho=1.0,
    max_iter_admm=2000,
    tol_abs=1e-4,
    tol_rel=1e-4,
):
    if method_name == "GLasso":
        Theta_hat, Z_hat, _ = glasso_admm(
            S,
            lam=float(lam_scalar),
            rho=rho,
            max_iter=max_iter_admm,
            tol_abs=tol_abs,
            tol_rel=tol_rel,
            return_Z=True,
        )
        return Theta_hat, Z_hat

    if method_name == "Gslope(Hybrid)":
        lam_bh = gslope_lambda_bh(p, n_obs, q=q_gs)
        Theta_hat, Z_hat, _ = gslope_admm(
            S,
            lam_vec=float(lam_scalar) * lam_bh,
            rho=rho,
            max_iter=max_iter_admm,
            tol_abs=tol_abs,
            tol_rel=tol_rel,
            adaptive_rho=False,
            return_Z=True,
        )
        return Theta_hat, Z_hat

    if method_name == "Gslope(ADMM)":
        lam_bh = gslope_lambda_bh(p, n_obs, q=q_gs)
        Theta_hat, Z_hat, _ = gslope_admm(
            S,
            lam_vec=float(lam_scalar) * lam_bh,
            rho=rho,
            max_iter=max_iter_admm,
            tol_abs=tol_abs,
            tol_rel=tol_rel,
            adaptive_rho=True,
            return_Z=True,
        )
        return Theta_hat, Z_hat

    if method_name == "L0(ADMM)":
        lam_bh = gslope_lambda_bh(p, n_obs, q=q_gs)
        tau_base = float(lam_bh[0])
        lam0 = 0.5 * rho * (float(lam_scalar) * tau_base) ** 2
        Theta_hat, Z_hat, _ = l0_glasso_admm(
            S,
            lam0=lam0,
            rho=rho,
            max_iter=max_iter_admm,
            tol_abs=tol_abs,
            tol_rel=tol_rel,
            return_Z=True,
        )
        return Theta_hat, Z_hat

    raise ValueError(f"Unknown method: {method_name}")


# =========================
# Pyvis plotting
# =========================
def safe_file_stem(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def plot_SP500_graph_pyvis(
    A_scad,
    dict_names,
    dict_labels,
    name_method,
    file_save_folder,
    show_inline=True,
):
    os.makedirs(file_save_folder, exist_ok=True)

    cluster_colors = [
        'red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow',
        'brown', 'pink', 'gray', 'lime', 'teal', 'navy', 'maroon', 'olive',
        'coral', 'gold', 'salmon', 'orchid', 'turquoise', 'plum', 'tan', 'violet',
        'khaki', 'indigo', 'chocolate', 'crimson', 'darkgreen', 'darkblue',
        'lightcoral', 'slateblue', 'peru'
    ]

    unique_labels = list(dict.fromkeys(dict_labels.values()))
    label_to_color = {
        label: cluster_colors[i % len(cluster_colors)]
        for i, label in enumerate(unique_labels)
    }

    adjacency = A_scad.copy()
    np.fill_diagonal(adjacency, 0.0)

    graph = nx.from_numpy_array(adjacency)
    graph = nx.relabel_nodes(graph, dict_names)

    if graph.number_of_edges() > 0:
        modularity_value = nx_comm.modularity(
            graph,
            nx_comm.greedy_modularity_communities(graph, weight="weight"),
            weight="weight",
        )
    else:
        modularity_value = 0.0

    node_to_label = {dict_names[i]: dict_labels[i] for i in dict_names}

    for u, v, d in graph.edges(data=True):
        d["value"] = float(d.get("weight", 1.0))
        label_u = node_to_label[u]
        label_v = node_to_label[v]

        if label_u == label_v:
            d["color"] = label_to_color[label_u]
        else:
            d["color"] = "#D3D3D3"

    nt = Network(height="900px", width="100%", cdn_resources="in_line")
    nt.set_options("""
        var options = {
          "layout": {
            "randomSeed": 7
          },
          "nodes": {
            "shadow": {"enabled": true},
            "size": 20,
            "font": {"size": 24}
          },
          "edges": {
            "arrowStrikethrough": false,
            "color": {"inherit": false},
            "font": {"size": 20},
            "shadow": {"enabled": true},
            "smooth": {
              "type": "continuous",
              "forceDirection": "none",
              "roundness": 1
            },
            "width": 3,
            "scaling": {
              "min": 0.25,
              "max": 8,
              "label": {"enabled": false}
            }
          },
          "physics": {
            "forceAtlas2Based": {"springLength": 100},
            "minVelocity": 0.75,
            "solver": "forceAtlas2Based",
            "stabilization": {
              "enabled": true,
              "iterations": 1200,
              "updateInterval": 25
            }
          }
        }
    """)
    nt.from_nx(graph)

    for node_idx, node_name in dict_names.items():
        label = dict_labels[node_idx]
        color = label_to_color[label]
        pyvis_node = nt.get_node(node_name)
        pyvis_node["color"] = color
        pyvis_node["title"] = f"Sector: {label}"

    nt.heading = f"{name_method}, m={modularity_value:.2f}"

    html_stem = safe_file_stem(name_method)
    html_name = f"SP500data_{html_stem}.html"
    html_path = os.path.join(file_save_folder, html_name)

    html_str = nt.generate_html(name=html_name)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_str)

    if show_inline:
        display(HTML(html_str))

    return html_path


# =========================
# Main experiment: exact paper-like flow
# =========================
sectors_name_num = {
    "Health Care": 10,
    "Materials": 10,
    "Utilities": 10,
}

stock_blacklist = ["ABC", "ABMD", "ALXN", "ANTM", "BLL"]

# Single fixed window, no train/test split
window_index = 3

# Same coarse lambda grid as paper
lambda_grid = np.exp(np.linspace(np.log(0.1), np.log(10.0), 20))

# Paper says "best clustering performance" for lambda selection
# We use MOD because MOD is the clustering metric, FS is edge-detection metric.
selection_metric = "MOD"

methods_real = ["GLasso", "Gslope(Hybrid)", "Gslope(ADMM)", "L0(ADMM)"]

result = pyreadr.read_r("./data/sp500_data.rds")
price_df_all = result[None]
sector_df_all = pd.read_csv("./data/sp500_sectors.csv")

Nday, p, stock_prices, X, S, dict_names, dict_labels, true_label = load_sp500_data(
    sectors_name_num=sectors_name_num,
    stock_blacklist=stock_blacklist,
    price_df=price_df_all,
    sector_df=sector_df_all,
    window_index=window_index,
    verbose=True,
)

A_true = labels_to_true_adjacency(true_label)

rows_curve = []
rows_best = []

for method in methods_real:
    fs_curve = []
    mod_curve = []
    A_by_lambda = {}

    for lam in tqdm(lambda_grid, desc=f"{method} lambda-grid", leave=False):
        Theta_hat, Z_hat = estimate_precision_real(
            method_name=method,
            S=S,
            n_obs=X.shape[0],
            p=p,
            lam_scalar=lam,
            q_gs=0.1,
            rho=1.0,
            max_iter_admm=2000,
            tol_abs=1e-4,
            tol_rel=1e-4,
        )

        A_pos, A_support, _ = positive_adjacency_and_support_from_theta_z(
            Theta_hat,
            Z_hat,
            eps_support=1e-12,
        )

        fs_val = fscore_from_support(A_support, A_true)
        mod_val = modularity_from_adjacency(A_pos)

        fs_curve.append(fs_val)
        mod_curve.append(mod_val)
        A_by_lambda[float(lam)] = A_pos

        rows_curve.append({
            "method": method,
            "lambda": float(lam),
            "FS": float(fs_val),
            "MOD": float(mod_val),
        })

    fs_curve = np.asarray(fs_curve)
    mod_curve = np.asarray(mod_curve)

    if selection_metric == "MOD":
        idx_star = int(np.argmax(mod_curve))
    elif selection_metric == "FS":
        idx_star = int(np.argmax(fs_curve))
    else:
        raise ValueError("selection_metric must be 'MOD' or 'FS'")

    lam_star = float(lambda_grid[idx_star])
    fs_star = float(fs_curve[idx_star])
    mod_star = float(mod_curve[idx_star])

    rows_best.append({
        "method": method,
        "selection_metric": selection_metric,
        "lambda_star": lam_star,
        "FS_at_lambda_star": fs_star,
        "MOD_at_lambda_star": mod_star,
    })

    # Diagnostic curve
    plt.figure(figsize=(6, 4))
    plt.plot(lambda_grid, fs_curve, marker="o", label="F-score")
    plt.plot(lambda_grid, mod_curve, marker="s", label="MOD")
    plt.axvline(lam_star, color="red", linestyle="--", lw=1.5, alpha=0.9)
    plt.xscale("log")
    plt.xlabel("lambda")
    plt.ylabel("score")
    plt.title(f"{method} | single-window selection")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Final graph at fixed lambda*
    out_dir = os.path.join("real_sp500_article_protocol", safe_file_stem(method))
    method_name = f"{method}_lambda={lam_star:.3f}_FS={fs_star:.2f}_MOD={mod_star:.2f}"
    plot_SP500_graph_pyvis(
        A_scad=A_by_lambda[lam_star],
        dict_names=dict_names,
        dict_labels=dict_labels,
        name_method=method_name,
        file_save_folder=out_dir,
        show_inline=True,
    )

df_curve = pd.DataFrame(rows_curve).sort_values(["method", "lambda"])
display(df_curve)

df_best = pd.DataFrame(rows_best).sort_values("method")
display(df_best)
