# -*- coding: utf-8 -*-
"""
Leak-free, unbiased, objective-consistent, multi-seed Federated Learning benchmark
on UCI Handwritten Digits.
Compares FedAvg, FedProx, SCAFFOLD (unbiased step-normalized sample-weighted),
FedNova (fixed global tau_bar_eff), and True-Epoch Centralized SGD.

Key methodological safeguards:
1. Strict three-way seed separation:
   - SPLIT_SEED = 2025 for two-stage stratified Train (1,237) / Val (200) / Test (360), zero overlap.
   - DEV_SEED = 123 strictly for validation-only hyperparameter tuning (disjoint from test seeds).
   - EVAL_SEEDS = [42, 100, 2024, 7, 99] for 5 held-out test evaluations.
2. Clean Dirichlet(alpha=0.1) partitioning with up to 2,000 rejection-sampling attempts
   (zero fallback triggered across all seeds; safe shuffle-before-pop fallback retained).
3. Exact unbiased Horvitz-Thompson partial-participation aggregation under uniform sampling
   without replacement (|S_t| = m, K = 20, inclusion probability m/K, p_k = n_k / N):
   - FedAvg / FedProx: w_{t+1} = w_t + (K / |S_t|) * sum_{k in S_t} p_k * (w_{k,tau_k}^(t) - w_t)
   - SCAFFOLD: step-normalized HT update using fixed tau_bar_eff = sum_k p_k * tau_k,
     preserving BOTH algebraic invariant c^(t) = sum_k p_k c_k^(t) AND exact zero-mean
     control-variate unbiasedness E_{S_t}[tau_bar_eff * (K/|S_t|) * sum_{k in S_t} p_k (c^(t) - c_k^(t))] = 0.
   - FedNova: fixed global tau_bar_eff = sum_k p_k * tau_k with HT weights (K/|S_t|) * p_k.
4. Symmetric validation-only LR sweep [0.03, 0.05, 0.08, 0.10, 0.12, 0.15] independently
   for FedAvg, SCAFFOLD, FedNova, and Centralized; FedProx uses FedAvg's optimal LR and sweeps mu.
5. True without-replacement epoch permutation for Centralized SGD (78 steps, 1,237 samples/epoch).
6. Unrounded aggregation (zero double-rounding error) + paired statistical tests (paired t-test,
   95% Student-t CI, Wilcoxon signed-rank, Cohen's dz) exported directly into results.json.
"""
import csv
import importlib.metadata as md
import json
import math
import os
import platform
import sys
import time
import numpy as np
from scipy import stats
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SPLIT_SEED = 2025
DEV_SEED = 123
EVAL_SEEDS = [42, 100, 2024, 7, 99]


def relu(x):
    return np.maximum(0.0, x)


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def init_params(in_dim=64, hidden_dim=64, out_dim=10, seed=DEV_SEED):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, math.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim))
    b1 = np.zeros(hidden_dim, dtype=np.float64)
    W2 = rng.normal(0.0, math.sqrt(2.0 / hidden_dim), size=(hidden_dim, out_dim))
    b2 = np.zeros(out_dim, dtype=np.float64)
    return [W1, b1, W2, b2]


def clone_params(params):
    return [p.copy() for p in params]


def zeros_like(params):
    return [np.zeros_like(p) for p in params]


def max_param_diff(params_a, params_b):
    return max(float(np.max(np.abs(a - b))) for a, b in zip(params_a, params_b))


def forward_eval(params, X, y):
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    a1 = relu(z1)
    logits = a1 @ W2 + b2
    probs = softmax(logits)
    n = X.shape[0]
    eps = 1e-12
    loss = -np.mean(np.log(np.clip(probs[np.arange(n), y], eps, 1.0)))
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == y) * 100.0)
    return float(loss), acc


def compute_grads(params, X, y, weight_decay=1e-4):
    W1, b1, W2, b2 = params
    n = X.shape[0]
    z1 = X @ W1 + b1
    a1 = relu(z1)
    logits = a1 @ W2 + b2
    probs = softmax(logits)

    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n

    dW2 = a1.T @ dlogits + weight_decay * W2
    db2 = np.sum(dlogits, axis=0)
    da1 = dlogits @ W2.T
    dz1 = da1 * (z1 > 0.0)
    dW1 = X.T @ dz1 + weight_decay * W1
    db1 = np.sum(dz1, axis=0)
    return [dW1, db1, dW2, db2]


def partition_dirichlet_non_iid(
    y, num_clients=20, alpha=0.1, min_samples=12, seed=DEV_SEED, max_attempts=2000
):
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(y))

    client_indices = [[] for _ in range(num_clients)]
    for attempt in range(1, max_attempts + 1):
        client_indices = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = np.where(y == c)[0]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            proportions = proportions / proportions.sum()
            cuts = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            splits = np.split(idx_c, cuts)
            for k in range(num_clients):
                client_indices[k].extend(splits[k].tolist())
        sizes = [len(ci) for ci in client_indices]
        if min(sizes) >= min_samples:
            for k in range(num_clients):
                rng.shuffle(client_indices[k])
            return [np.array(ci, dtype=int) for ci in client_indices], attempt, False

    # Safe unbiased fallback: shuffle all clients before popping so class order never biases transfer
    for k in range(num_clients):
        rng.shuffle(client_indices[k])
    for k in range(num_clients):
        while len(client_indices[k]) < min_samples:
            largest = int(np.argmax([len(ci) for ci in client_indices]))
            client_indices[k].append(client_indices[largest].pop())
    for k in range(num_clients):
        rng.shuffle(client_indices[k])
    return [np.array(ci, dtype=int) for ci in client_indices], max_attempts, True


def get_batch_indices(n_samples, batch_size, rng):
    if n_samples <= batch_size:
        idx = np.arange(n_samples)
        rng.shuffle(idx)
        return idx
    return rng.choice(n_samples, size=batch_size, replace=False)


def run_centralized(
    X_train,
    y_train,
    X_eval,
    y_eval,
    rounds=100,
    lr=0.08,
    batch_size=16,
    weight_decay=1e-4,
    seed=DEV_SEED,
    allow_nonfinite=False,
):
    """True without-replacement epoch centralized SGD reference (1 full pass per epoch)."""
    rng = np.random.default_rng(seed + 999)
    params = init_params(seed=seed)
    n_train = len(X_train)
    steps_per_epoch = math.ceil(n_train / batch_size)
    accs, losses = [], []
    total_steps = 0
    total_sample_grads = 0

    for _ in range(rounds):
        perm = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            grads = compute_grads(params, X_train[idx], y_train[idx], weight_decay=weight_decay)
            for i in range(len(params)):
                params[i] -= lr * grads[i]
            total_steps += 1
            total_sample_grads += len(idx)
        loss, acc = forward_eval(params, X_eval, y_eval)
        if not math.isfinite(loss):
            if allow_nonfinite:
                return {
                    "acc": accs,
                    "loss": losses,
                    "steps_per_epoch": steps_per_epoch,
                    "total_steps": total_steps,
                    "total_sample_grads": total_sample_grads,
                    "diverged": True,
                }
            raise AssertionError("Centralized loss became non-finite")
        losses.append(loss)
        accs.append(acc)

    return {
        "acc": accs,
        "loss": losses,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "total_sample_grads": total_sample_grads,
        "diverged": False,
    }


def run_federated(
    algo_name,
    X_train,
    y_train,
    X_eval,
    y_eval,
    client_splits,
    tau_k,
    selected_schedule,
    rounds=100,
    lr=0.08,
    eta_g=1.0,
    mu=0.05,
    batch_size=16,
    weight_decay=1e-4,
    seed=DEV_SEED,
    check_scaffold_invariant=True,
    allow_nonfinite=False,
):
    rng = np.random.default_rng(seed + 100)
    num_clients = len(client_splits)
    n_k = np.array([len(s) for s in client_splits], dtype=np.float64)
    N_total = float(np.sum(n_k))
    p_k_global = n_k / N_total
    tau_arr = np.array(tau_k, dtype=np.float64)
    tau_bar_eff = float(np.sum(p_k_global * tau_arr))

    w_global = init_params(seed=seed)
    c_global = zeros_like(w_global)
    c_locals = [zeros_like(w_global) for _ in range(num_clients)]

    accs, losses = [], []
    max_invariant_err = 0.0
    max_cv_zero_mean_err = 0.0
    total_local_steps = 0
    total_sample_grads = 0
    last_seen = [-1] * num_clients
    staleness_values = []

    for t in range(rounds):
        S_t = selected_schedule[t]
        ht_scale = num_clients / float(len(S_t))

        for k in S_t:
            if last_seen[k] >= 0:
                staleness_values.append(t - last_seen[k])
            last_seen[k] = t

        if algo_name in ("FedAvg", "FedProx"):
            delta_w = zeros_like(w_global)
            for k in S_t:
                w_local = clone_params(w_global)
                Xk, yk = X_train[client_splits[k]], y_train[client_splits[k]]
                steps = int(tau_k[k])
                for _ in range(steps):
                    bidx = get_batch_indices(len(Xk), batch_size, rng)
                    grads = compute_grads(w_local, Xk[bidx], yk[bidx], weight_decay=weight_decay)
                    for i in range(len(w_local)):
                        if algo_name == "FedProx":
                            grads[i] += mu * (w_local[i] - w_global[i])
                        w_local[i] -= lr * grads[i]
                    total_local_steps += 1
                    total_sample_grads += len(bidx)
                wt_k = ht_scale * p_k_global[k]
                for i in range(len(w_global)):
                    delta_w[i] += wt_k * (w_local[i] - w_global[i])
            for i in range(len(w_global)):
                w_global[i] += eta_g * delta_w[i]

        elif algo_name == "SCAFFOLD":
            delta_w_weighted = zeros_like(w_global)
            delta_c_weighted = zeros_like(w_global)
            for k in S_t:
                w_local = clone_params(w_global)
                Xk, yk = X_train[client_splits[k]], y_train[client_splits[k]]
                steps = int(tau_k[k])
                c_k = c_locals[k]
                for _ in range(steps):
                    bidx = get_batch_indices(len(Xk), batch_size, rng)
                    grads = compute_grads(w_local, Xk[bidx], yk[bidx], weight_decay=weight_decay)
                    for i in range(len(w_local)):
                        w_local[i] -= lr * (grads[i] - c_k[i] + c_global[i])
                    total_local_steps += 1
                    total_sample_grads += len(bidx)
                c_k_new = zeros_like(w_global)
                p_glob = p_k_global[k]
                wt_k = ht_scale * p_glob * (tau_bar_eff / steps)
                for i in range(len(w_global)):
                    c_k_new[i] = c_k[i] - c_global[i] + (w_global[i] - w_local[i]) / (steps * lr)
                    delta_w_weighted[i] += wt_k * (w_local[i] - w_global[i])
                    delta_c_weighted[i] += p_glob * (c_k_new[i] - c_k[i])
                c_locals[k] = c_k_new
            for i in range(len(w_global)):
                w_global[i] += eta_g * delta_w_weighted[i]
                c_global[i] += delta_c_weighted[i]

            if check_scaffold_invariant:
                expected_c = zeros_like(w_global)
                cv_bias_vec = zeros_like(w_global)
                for k in range(num_clients):
                    pk = p_k_global[k]
                    for i in range(len(w_global)):
                        expected_c[i] += pk * c_locals[k][i]
                        cv_bias_vec[i] += tau_bar_eff * pk * (c_global[i] - c_locals[k][i])
                inv_err = math.sqrt(
                    sum(float(np.sum((c_global[i] - expected_c[i]) ** 2)) for i in range(len(w_global)))
                )
                cv_err = math.sqrt(
                    sum(float(np.sum(cv_bias_vec[i] ** 2)) for i in range(len(w_global)))
                )
                max_invariant_err = max(max_invariant_err, inv_err)
                max_cv_zero_mean_err = max(max_cv_zero_mean_err, cv_err)
                if not allow_nonfinite:
                    assert inv_err < 1e-10, f"SCAFFOLD algebraic invariant violated at round {t}: err={inv_err}"
                    assert cv_err < 1e-10, f"SCAFFOLD zero-mean CV invariant violated at round {t}: err={cv_err}"

        elif algo_name == "FedNova":
            norm_delta_sum = zeros_like(w_global)
            for k in S_t:
                w_local = clone_params(w_global)
                Xk, yk = X_train[client_splits[k]], y_train[client_splits[k]]
                steps = int(tau_k[k])
                for _ in range(steps):
                    bidx = get_batch_indices(len(Xk), batch_size, rng)
                    grads = compute_grads(w_local, Xk[bidx], yk[bidx], weight_decay=weight_decay)
                    for i in range(len(w_local)):
                        w_local[i] -= lr * grads[i]
                    total_local_steps += 1
                    total_sample_grads += len(bidx)
                wt_k = ht_scale * p_k_global[k]
                for i in range(len(w_global)):
                    d_k = (w_global[i] - w_local[i]) / (lr * steps)
                    norm_delta_sum[i] += wt_k * d_k
            for i in range(len(w_global)):
                w_global[i] -= eta_g * lr * tau_bar_eff * norm_delta_sum[i]

        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")

        loss, acc = forward_eval(w_global, X_eval, y_eval)
        if not math.isfinite(loss):
            if allow_nonfinite:
                return {
                    "acc": accs,
                    "loss": losses,
                    "final_params": w_global,
                    "max_scaffold_invariant_err": max_invariant_err,
                    "max_scaffold_cv_zero_mean_err": max_cv_zero_mean_err,
                    "tau_bar_eff": tau_bar_eff,
                    "total_local_steps": total_local_steps,
                    "total_sample_grads": total_sample_grads,
                    "mean_staleness": float(np.mean(staleness_values)) if staleness_values else 0.0,
                    "max_staleness": int(max(staleness_values)) if staleness_values else 0,
                    "diverged": True,
                }
            raise AssertionError(f"{algo_name} loss became non-finite at round {t}")
        losses.append(loss)
        accs.append(acc)

    return {
        "acc": accs,
        "loss": losses,
        "final_params": w_global,
        "max_scaffold_invariant_err": max_invariant_err,
        "max_scaffold_cv_zero_mean_err": max_cv_zero_mean_err,
        "tau_bar_eff": tau_bar_eff,
        "total_local_steps": total_local_steps,
        "total_sample_grads": total_sample_grads,
        "mean_staleness": float(np.mean(staleness_values)) if staleness_values else 0.0,
        "max_staleness": int(max(staleness_values)) if staleness_values else 0,
        "diverged": False,
    }


def verify_mathematical_invariants(X_train, y_train, X_val, y_val, client_splits, selected_schedule):
    """Runtime assertions verifying exact algebraic equivalence and unbiasedness invariants."""
    num_clients = len(client_splits)
    m = len(selected_schedule[0])
    n_k = np.array([len(s) for s in client_splits], dtype=np.float64)
    p_k = n_k / np.sum(n_k)

    # 1. Exact Horvitz-Thompson unbiased weight sum: sum_k (m/K) * (K/m) * p_k == 1.0
    ht_expected_weight_sum = float(np.sum((m / float(num_clients)) * (num_clients / float(m)) * p_k))
    ht_err = abs(ht_expected_weight_sum - 1.0)
    assert ht_err < 1e-12, f"HT unbiased weight sum violated: err={ht_err}"

    # 2. FedNova(equal tau, eta_g=1.0) == FedAvg
    equal_tau = [5 for _ in client_splits]
    r_fedavg = run_federated(
        "FedAvg", X_train, y_train, X_val, y_val, client_splits, equal_tau, selected_schedule,
        rounds=10, lr=0.08, seed=DEV_SEED
    )
    r_fednova_eq = run_federated(
        "FedNova", X_train, y_train, X_val, y_val, client_splits, equal_tau, selected_schedule,
        rounds=10, lr=0.08, eta_g=1.0, seed=DEV_SEED
    )
    diff_nova = max_param_diff(r_fedavg["final_params"], r_fednova_eq["final_params"])
    assert diff_nova < 1e-11, f"FedNova!=FedAvg for equal tau_k: diff={diff_nova}"

    # 3. FedProx(mu=0) == FedAvg
    uneven_tau = [3 + (i % 10) for i in range(len(client_splits))]
    r_fedavg_u = run_federated(
        "FedAvg", X_train, y_train, X_val, y_val, client_splits, uneven_tau, selected_schedule,
        rounds=10, lr=0.08, seed=DEV_SEED
    )
    r_fedprox_0 = run_federated(
        "FedProx", X_train, y_train, X_val, y_val, client_splits, uneven_tau, selected_schedule,
        rounds=10, lr=0.08, mu=0.0, seed=DEV_SEED
    )
    diff_prox0 = max_param_diff(r_fedavg_u["final_params"], r_fedprox_0["final_params"])
    assert diff_prox0 < 1e-12, f"FedProx(mu=0)!=FedAvg: diff={diff_prox0}"

    # 4. SCAFFOLD algebraic invariant + zero-mean CV unbiasedness under uneven tau_k and partial participation
    r_scaf = run_federated(
        "SCAFFOLD", X_train, y_train, X_val, y_val, client_splits, uneven_tau, selected_schedule,
        rounds=10, lr=0.08, eta_g=1.0, seed=DEV_SEED, check_scaffold_invariant=True
    )
    assert r_scaf["max_scaffold_invariant_err"] < 1e-10
    assert r_scaf["max_scaffold_cv_zero_mean_err"] < 1e-10

    msg = (
        f"[INVARIANTS VERIFIED] HT_sum_err={ht_err:.2e}; "
        f"FedNova(equal tau)==FedAvg max_diff={diff_nova:.2e}; "
        f"FedProx(mu=0)==FedAvg max_diff={diff_prox0:.2e}; "
        f"SCAFFOLD_alg_err={r_scaf['max_scaffold_invariant_err']:.2e}; "
        f"SCAFFOLD_cv_zero_mean_err={r_scaf['max_scaffold_cv_zero_mean_err']:.2e}"
    )
    return msg


def summarize_single_run_raw(hist):
    """Compute unrounded metrics to prevent double-rounding bias during cross-seed aggregation."""
    accs = np.array(hist["acc"], dtype=np.float64)
    losses = np.array(hist["loss"], dtype=np.float64)

    def first_round_reaching(target):
        idx = np.where(accs >= target)[0]
        return int(idx[0] + 1) if len(idx) > 0 else None

    return {
        "acc_r25": float(accs[24]),
        "acc_r50": float(accs[49]),
        "acc_r100": float(accs[-1]),
        "best_acc": float(np.max(accs)),
        "mean_last20_acc": float(np.mean(accs[-20:])),
        "intra_temporal_sd_last20": float(np.std(accs[-20:], ddof=1)),
        "final_loss": float(losses[-1]),
        "rounds_to_80": first_round_reaching(80.0),
        "rounds_to_85": first_round_reaching(85.0),
        "rounds_to_90": first_round_reaching(90.0),
    }


def round_summary_dict(raw_s):
    return {
        "acc_r25": round(raw_s["acc_r25"], 4),
        "acc_r50": round(raw_s["acc_r50"], 4),
        "acc_r100": round(raw_s["acc_r100"], 4),
        "best_acc": round(raw_s["best_acc"], 4),
        "mean_last20_acc": round(raw_s["mean_last20_acc"], 4),
        "intra_temporal_sd_last20": round(raw_s["intra_temporal_sd_last20"], 4),
        "final_loss": round(raw_s["final_loss"], 5),
        "rounds_to_80": raw_s["rounds_to_80"],
        "rounds_to_85": raw_s["rounds_to_85"],
        "rounds_to_90": raw_s["rounds_to_90"],
    }


def aggregate_across_seeds(per_seed_runs, raw_summaries):
    """Aggregate strictly from unrounded raw metrics to eliminate double-rounding error."""
    accs_mat = np.array([r["raw_acc"] for r in per_seed_runs], dtype=np.float64)
    losses_mat = np.array([r["raw_loss"] for r in per_seed_runs], dtype=np.float64)

    def mean_sd(vals, dec=2):
        arr = np.array(vals, dtype=np.float64)
        return round(float(np.mean(arr)), dec), round(float(np.std(arr, ddof=1)), dec)

    def round_reach_stats(key):
        vals = [s[key] for s in raw_summaries if s[key] is not None]
        if not vals:
            return {"mean": None, "sd": None, "reached_seeds": 0}
        return {
            "mean": round(float(np.mean(vals)), 1),
            "sd": round(float(np.std(vals, ddof=1)), 1) if len(vals) > 1 else 0.0,
            "reached_seeds": len(vals),
        }

    r25_m, r25_s = mean_sd([s["acc_r25"] for s in raw_summaries], 2)
    r50_m, r50_s = mean_sd([s["acc_r50"] for s in raw_summaries], 2)
    r100_m, r100_s = mean_sd([s["acc_r100"] for s in raw_summaries], 2)
    l20_m, l20_s = mean_sd([s["mean_last20_acc"] for s in raw_summaries], 2)
    intra_sd_m, intra_sd_s = mean_sd([s["intra_temporal_sd_last20"] for s in raw_summaries], 2)
    loss_m, loss_s = mean_sd([s["final_loss"] for s in raw_summaries], 4)

    return {
        "mean_acc_curve": np.round(np.mean(accs_mat, axis=0), 4).tolist(),
        "inter_seed_sd_acc_curve": np.round(np.std(accs_mat, axis=0, ddof=1), 4).tolist(),
        "mean_loss_curve": np.round(np.mean(losses_mat, axis=0), 5).tolist(),
        "inter_seed_sd_loss_curve": np.round(np.std(losses_mat, axis=0, ddof=1), 5).tolist(),
        "summary": {
            "acc_r25_mean": r25_m,
            "acc_r25_inter_seed_sd": r25_s,
            "acc_r50_mean": r50_m,
            "acc_r50_inter_seed_sd": r50_s,
            "acc_r100_mean": r100_m,
            "acc_r100_inter_seed_sd": r100_s,
            "mean_last20_acc_mean": l20_m,
            "mean_last20_inter_seed_sd": l20_s,
            "mean_intra_temporal_sd_last20": intra_sd_m,
            "sd_intra_temporal_sd_last20": intra_sd_s,
            "final_loss_mean": loss_m,
            "final_loss_inter_seed_sd": loss_s,
            "rounds_to_85": round_reach_stats("rounds_to_85"),
            "rounds_to_90": round_reach_stats("rounds_to_90"),
        },
    }


def compute_paired_statistics(raw_summaries_by_algo):
    """Compute exact paired t-test, 95% Student-t CI, Wilcoxon signed-rank p, and Cohen's dz."""
    pairs = [
        ("SCAFFOLD", "FedAvg"),
        ("SCAFFOLD", "FedProx"),
        ("SCAFFOLD", "FedNova"),
        ("FedProx", "FedAvg"),
        ("FedNova", "FedAvg"),
        ("Centralized", "SCAFFOLD"),
    ]
    metrics = ["mean_last20_acc", "acc_r100", "final_loss", "rounds_to_90"]
    results = {}

    for metric in metrics:
        m_res = {}
        for a1, a2 in pairs:
            v1_raw = [s[metric] for s in raw_summaries_by_algo[a1]]
            v2_raw = [s[metric] for s in raw_summaries_by_algo[a2]]
            if any(v is None for v in v1_raw) or any(v is None for v in v2_raw):
                m_res[f"{a1}_minus_{a2}"] = {"available": False}
                continue
            v1 = np.array(v1_raw, dtype=np.float64)
            v2 = np.array(v2_raw, dtype=np.float64)
            diff = v1 - v2
            n = len(diff)
            mean_d = float(np.mean(diff))
            sd_d = float(np.std(diff, ddof=1))
            se_d = sd_d / math.sqrt(n)
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            ci_lo = mean_d - t_crit * se_d
            ci_hi = mean_d + t_crit * se_d

            if sd_d == 0.0:
                t_stat = 0.0
                p_val = 1.0
                dz = 0.0
            else:
                t_stat_obj, p_val_obj = stats.ttest_rel(v1, v2)
                t_stat = float(t_stat_obj)
                p_val = float(p_val_obj)
                dz = mean_d / sd_d

            if np.all(diff == 0.0):
                wp_val = 1.0
            else:
                wp_val = float(stats.wilcoxon(diff).pvalue)

            wins_a1 = int(np.sum(diff > 0))
            wins_a2 = int(np.sum(diff < 0))
            ties = int(np.sum(diff == 0))

            m_res[f"{a1}_minus_{a2}"] = {
                "available": True,
                "n_pairs": n,
                "df": n - 1,
                "mean_diff": round(mean_d, 5),
                "paired_sd": round(sd_d, 5),
                "ci95_low": round(ci_lo, 5),
                "ci95_high": round(ci_hi, 5),
                "t_stat": round(t_stat, 4),
                "p_value_ttest": float(f"{p_val:.6g}"),
                "p_value_wilcoxon": round(wp_val, 4),
                "cohens_dz": round(dz, 3),
                "wins_first": wins_a1,
                "wins_second": wins_a2,
                "ties": ties,
                "per_seed_diffs": [round(float(x), 5) for x in diff],
            }
        results[metric] = m_res
    return results


def main():
    t0 = time.time()
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    digits = load_digits()
    X = digits.data.astype(np.float64) / 16.0
    y = digits.target.astype(int)

    all_idx = np.arange(len(y))
    dev_idx, test_idx = train_test_split(all_idx, test_size=360, stratify=y, random_state=SPLIT_SEED)
    train_idx, val_idx = train_test_split(dev_idx, test_size=200, stratify=y[dev_idx], random_state=SPLIT_SEED)

    # Strict zero-leakage index assertions
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(y)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    num_clients = 20
    rounds = 100
    participate_frac = 0.4
    m_per_round = int(num_clients * participate_frac)
    batch_size = 16
    weight_decay = 1e-4

    log("=" * 78)
    log("UNBIASED, LEAK-FREE, MULTI-SEED FEDERATED LEARNING BENCHMARK ON UCI DIGITS")
    log("=" * 78)
    log(
        f"Seeds: SPLIT_SEED={SPLIT_SEED}, DEV_SEED={DEV_SEED}, EVAL_SEEDS={EVAL_SEEDS} "
        f"(disjoint={DEV_SEED not in EVAL_SEEDS and SPLIT_SEED not in EVAL_SEEDS})"
    )
    log(f"Split sizes: total={len(y)}, train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # Validation-only setup on DEV_SEED (completely disjoint from EVAL_SEEDS)
    dev_splits, dev_attempts, dev_fallback = partition_dirichlet_non_iid(
        y_train, num_clients=num_clients, alpha=0.1, min_samples=12, seed=DEV_SEED
    )
    assert not dev_fallback, "DEV_SEED hit Dirichlet fallback unexpectedly"
    dev_rng = np.random.default_rng(DEV_SEED)
    dev_tau_k = dev_rng.integers(3, 21, size=num_clients).tolist()
    dev_schedule = [dev_rng.choice(num_clients, size=m_per_round, replace=False).tolist() for _ in range(rounds)]
    log(f"[DEV PARTITION] seed={DEV_SEED}, attempts={dev_attempts}, fallback={dev_fallback}")

    inv_msg = verify_mathematical_invariants(X_train, y_train, X_val, y_val, dev_splits, dev_schedule)
    log(inv_msg)

    # Symmetric validation-only LR sweep independently for each algorithm
    lr_candidates = [0.03, 0.05, 0.08, 0.10, 0.12, 0.15]
    validation_lr_sweeps = {}
    selected_lr_by_algo = {}

    for algo in ["FedAvg", "SCAFFOLD", "FedNova"]:
        sweep = {}
        best_lr = lr_candidates[0]
        best_score = -1.0
        for lr_cand in lr_candidates:
            h_val = run_federated(
                algo, X_train, y_train, X_val, y_val, dev_splits, dev_tau_k, dev_schedule,
                rounds=rounds, lr=lr_cand, eta_g=1.0, batch_size=batch_size,
                weight_decay=weight_decay, seed=DEV_SEED, allow_nonfinite=True,
                check_scaffold_invariant=(algo == "SCAFFOLD"),
            )
            score = -1.0 if h_val["diverged"] else float(np.mean(h_val["acc"][-20:]))
            sweep[str(lr_cand)] = None if h_val["diverged"] else round(score, 2)
            if score > best_score:
                best_score = score
                best_lr = lr_cand
        validation_lr_sweeps[algo] = sweep
        selected_lr_by_algo[algo] = best_lr
        log(f"[VAL-ONLY LR TUNING {algo:11s}] candidates={sweep} -> selected eta_L={best_lr}")

    # Symmetric validation-only LR sweep for Centralized
    cent_sweep = {}
    best_cent_lr = lr_candidates[0]
    best_cent_score = -1.0
    for lr_cand in lr_candidates:
        h_val = run_centralized(
            X_train, y_train, X_val, y_val,
            rounds=rounds, lr=lr_cand, batch_size=batch_size,
            weight_decay=weight_decay, seed=DEV_SEED, allow_nonfinite=True,
        )
        score = -1.0 if h_val["diverged"] else float(np.mean(h_val["acc"][-20:]))
        cent_sweep[str(lr_cand)] = None if h_val["diverged"] else round(score, 2)
        if score > best_cent_score:
            best_cent_score = score
            best_cent_lr = lr_cand
    validation_lr_sweeps["Centralized"] = cent_sweep
    selected_lr_by_algo["Centralized"] = best_cent_lr
    log(f"[VAL-ONLY LR TUNING Centralized] candidates={cent_sweep} -> selected eta_L={best_cent_lr}")

    # Controlled ablation for FedProx: keep FedAvg's optimal LR and tune mu strictly on Validation set
    fedprox_lr = selected_lr_by_algo["FedAvg"]
    selected_lr_by_algo["FedProx"] = fedprox_lr
    mu_candidates = [0.005, 0.01, 0.05, 0.1, 0.2, 0.5]
    mu_val_results = {}
    best_mu = mu_candidates[0]
    best_mu_score = -1.0
    for mu_cand in mu_candidates:
        h_val = run_federated(
            "FedProx", X_train, y_train, X_val, y_val, dev_splits, dev_tau_k, dev_schedule,
            rounds=rounds, lr=fedprox_lr, eta_g=1.0, mu=mu_cand,
            batch_size=batch_size, weight_decay=weight_decay, seed=DEV_SEED, allow_nonfinite=True,
        )
        score = -1.0 if h_val["diverged"] else float(np.mean(h_val["acc"][-20:]))
        mu_val_results[str(mu_cand)] = None if h_val["diverged"] else round(score, 2)
        if score > best_mu_score:
            best_mu_score = score
            best_mu = mu_cand
    validation_lr_sweeps["FedProx"] = {"inherited_from_FedAvg": fedprox_lr}
    log(f"[VAL-ONLY MU TUNING FedProx(lr={fedprox_lr})] candidates={mu_val_results} -> selected mu={best_mu}")

    # Evaluate all 5 independent seeds on held-out Test set
    algos = ["FedAvg", "FedProx", "SCAFFOLD", "FedNova", "Centralized"]
    per_seed_records = {a: [] for a in algos}
    per_seed_internal = {a: [] for a in algos}
    raw_summaries_by_algo = {a: [] for a in algos}
    seed_metadata = {}
    client_partitions_export = {
        "split_seed": SPLIT_SEED,
        "train_indices": [int(i) for i in train_idx],
        "val_indices": [int(i) for i in val_idx],
        "test_indices": [int(i) for i in test_idx],
        "dev_seed": DEV_SEED,
        "dev_client_indices": [[int(i) for i in s] for s in dev_splits],
        "eval_client_indices": {},
    }

    max_scaffold_err_overall = 0.0
    max_scaffold_cv_err_overall = 0.0
    fl_steps_list, fl_samples_list, staleness_means, staleness_maxes = [], [], [], []
    cent_steps_list, cent_samples_list = [], []

    for seed in EVAL_SEEDS:
        splits, attempts, used_fallback = partition_dirichlet_non_iid(
            y_train, num_clients=num_clients, alpha=0.1, min_samples=12, seed=seed
        )
        assert not used_fallback, f"EVAL seed {seed} unexpectedly triggered Dirichlet fallback"
        rng = np.random.default_rng(seed)
        tau_k = rng.integers(3, 21, size=num_clients).tolist()
        schedule = [rng.choice(num_clients, size=m_per_round, replace=False).tolist() for _ in range(rounds)]
        sizes = [int(len(s)) for s in splits]
        nk_arr = np.array(sizes, dtype=np.float64)
        pk_arr = nk_arr / nk_arr.sum()
        tau_bar_eff = float(np.sum(pk_arr * np.array(tau_k, dtype=np.float64)))

        client_partitions_export["eval_client_indices"][str(seed)] = [
            [int(i) for i in s] for s in splits
        ]
        seed_metadata[str(seed)] = {
            "dirichlet_attempts": attempts,
            "dirichlet_fallback_used": used_fallback,
            "client_sample_sizes": sizes,
            "min_client_samples": min(sizes),
            "max_client_samples": max(sizes),
            "tau_k_per_client": tau_k,
            "tau_k_mean": round(float(np.mean(tau_k)), 2),
            "tau_bar_eff": round(tau_bar_eff, 4),
        }

        for algo in ["FedAvg", "FedProx", "SCAFFOLD", "FedNova"]:
            res_run = run_federated(
                algo, X_train, y_train, X_test, y_test, splits, tau_k, schedule,
                rounds=rounds, lr=selected_lr_by_algo[algo], eta_g=1.0, mu=best_mu,
                batch_size=batch_size, weight_decay=weight_decay, seed=seed,
                check_scaffold_invariant=True,
            )
            if algo == "FedAvg":
                fl_steps_list.append(res_run["total_local_steps"])
                fl_samples_list.append(res_run["total_sample_grads"])
                staleness_means.append(res_run["mean_staleness"])
                staleness_maxes.append(res_run["max_staleness"])
            if algo == "SCAFFOLD":
                max_scaffold_err_overall = max(max_scaffold_err_overall, res_run["max_scaffold_invariant_err"])
                max_scaffold_cv_err_overall = max(max_scaffold_cv_err_overall, res_run["max_scaffold_cv_zero_mean_err"])

            raw_s = summarize_single_run_raw(res_run)
            raw_summaries_by_algo[algo].append(raw_s)
            per_seed_internal[algo].append({"raw_acc": res_run["acc"], "raw_loss": res_run["loss"]})
            per_seed_records[algo].append({
                "seed": seed,
                "lr_used": selected_lr_by_algo[algo],
                "total_local_steps": res_run["total_local_steps"],
                "total_sample_grads": res_run["total_sample_grads"],
                "acc": [round(float(v), 4) for v in res_run["acc"]],
                "loss": [round(float(v), 5) for v in res_run["loss"]],
                "summary": round_summary_dict(raw_s),
            })

        cent_run = run_centralized(
            X_train, y_train, X_test, y_test,
            rounds=rounds, lr=selected_lr_by_algo["Centralized"],
            batch_size=batch_size, weight_decay=weight_decay, seed=seed,
        )
        cent_steps_list.append(cent_run["total_steps"])
        cent_samples_list.append(cent_run["total_sample_grads"])
        raw_cs = summarize_single_run_raw(cent_run)
        raw_summaries_by_algo["Centralized"].append(raw_cs)
        per_seed_internal["Centralized"].append({"raw_acc": cent_run["acc"], "raw_loss": cent_run["loss"]})
        per_seed_records["Centralized"].append({
            "seed": seed,
            "lr_used": selected_lr_by_algo["Centralized"],
            "total_steps": cent_run["total_steps"],
            "total_sample_grads": cent_run["total_sample_grads"],
            "acc": [round(float(v), 4) for v in cent_run["acc"]],
            "loss": [round(float(v), 5) for v in cent_run["loss"]],
            "summary": round_summary_dict(raw_cs),
        })

    log(
        f"[SCAFFOLD INVARIANTS ALL SEEDS/ROUNDS] "
        f"max ||c^(t) - sum p_k c_k^(t)||_2 = {max_scaffold_err_overall:.2e}; "
        f"max ||tau_bar * sum p_k (c^(t) - c_k^(t))||_2 = {max_scaffold_cv_err_overall:.2e}"
    )

    aggregated = {
        algo: aggregate_across_seeds(per_seed_internal[algo], raw_summaries_by_algo[algo])
        for algo in algos
    }
    paired_tests = compute_paired_statistics(raw_summaries_by_algo)

    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": md.version("numpy"),
        "scikit_learn": md.version("scikit-learn"),
        "scipy": md.version("scipy"),
    }

    compute_budget = {
        "fl_total_local_steps_per_run": fl_steps_list,
        "fl_mean_total_local_steps": round(float(np.mean(fl_steps_list)), 1),
        "fl_mean_local_steps_per_round": round(float(np.mean(fl_steps_list)) / rounds, 1),
        "fl_total_sample_grads_per_run": fl_samples_list,
        "fl_mean_total_sample_grads": round(float(np.mean(fl_samples_list)), 1),
        "centralized_steps_per_epoch": math.ceil(len(train_idx) / batch_size),
        "centralized_total_steps": int(cent_steps_list[0]),
        "centralized_total_sample_grads": int(cent_samples_list[0]),
        "client_staleness_mean_across_seeds": round(float(np.mean(staleness_means)), 2),
        "client_staleness_max_overall": int(max(staleness_maxes)),
    }

    config = {
        "repository_url": "https://github.com/quangtd2610/Federated-Learning-",
        "dataset": "UCI Handwritten Digits (sklearn.datasets.load_digits)",
        "environment": env_info,
        "num_samples_total": int(len(y)),
        "num_train": int(len(train_idx)),
        "num_val": int(len(val_idx)),
        "num_test": int(len(test_idx)),
        "num_features": 64,
        "num_classes": 10,
        "model": "MLP (64 -> 64 ReLU -> 10 Softmax)",
        "weight_decay": weight_decay,
        "num_clients": num_clients,
        "clients_per_round": m_per_round,
        "participation_fraction": participate_frac,
        "sampling_scheme": "Uniform without replacement (exact Horvitz-Thompson scale K/|S_t|)",
        "rounds": rounds,
        "dirichlet_alpha": 0.1,
        "min_samples_per_client": 12,
        "tau_k_range": [3, 20],
        "batch_size": batch_size,
        "split_seed": SPLIT_SEED,
        "dev_seed_for_tuning": DEV_SEED,
        "eval_seeds": EVAL_SEEDS,
        "dev_dirichlet_attempts": dev_attempts,
        "lr_candidates": lr_candidates,
        "validation_lr_sweeps": validation_lr_sweeps,
        "selected_lr_by_algo": selected_lr_by_algo,
        "global_lr_eta_g": 1.0,
        "mu_candidates": mu_candidates,
        "validation_mu_sweep": mu_val_results,
        "selected_fedprox_mu": best_mu,
        "compute_budget": compute_budget,
        "seed_partitions": seed_metadata,
        "max_scaffold_invariant_error": max_scaffold_err_overall,
        "max_scaffold_cv_zero_mean_error": max_scaffold_cv_err_overall,
    }

    output = {
        "config": config,
        "aggregated": aggregated,
        "paired_tests": paired_tests,
        "per_seed": per_seed_records,
    }

    out_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "client_partitions.json"), "w", encoding="utf-8") as f:
        json.dump(client_partitions_export, f, ensure_ascii=False)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Export per_seed_summary.csv
    with open(os.path.join(out_dir, "per_seed_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Algorithm", "Seed", "LR_Used", "Acc_R25", "Acc_R50", "Acc_R100", "Best_Acc",
            "Mean_Last20_Acc", "Intra_Temporal_SD_Last20", "Final_Loss",
            "Rounds_to_80", "Rounds_to_85", "Rounds_to_90",
        ])
        for algo in algos:
            for rec in per_seed_records[algo]:
                s = rec["summary"]
                writer.writerow([
                    algo, rec["seed"], rec["lr_used"], s["acc_r25"], s["acc_r50"], s["acc_r100"],
                    s["best_acc"], s["mean_last20_acc"], s["intra_temporal_sd_last20"],
                    s["final_loss"], s["rounds_to_80"], s["rounds_to_85"], s["rounds_to_90"],
                ])

    # Export per_round_metrics.csv
    with open(os.path.join(out_dir, "per_round_metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm", "Round", "Mean_Test_Acc", "InterSeed_SD_Acc", "Mean_Test_Loss", "InterSeed_SD_Loss"])
        for algo in algos:
            ag = aggregated[algo]
            for r_idx in range(rounds):
                writer.writerow([
                    algo,
                    r_idx + 1,
                    ag["mean_acc_curve"][r_idx],
                    ag["inter_seed_sd_acc_curve"][r_idx],
                    ag["mean_loss_curve"][r_idx],
                    ag["inter_seed_sd_loss_curve"][r_idx],
                ])

    log("\n--- HELD-OUT TEST SUMMARY ACROSS 5 SEEDS (MEAN +/- INTER-SEED SD) ---")
    for algo in algos:
        s = aggregated[algo]["summary"]
        r85 = s["rounds_to_85"]
        r90 = s["rounds_to_90"]
        r85_str = f"{r85['mean']:.1f}+/-{r85['sd']:.1f} ({r85['reached_seeds']}/5)" if r85["mean"] is not None else "N/A"
        r90_str = f"{r90['mean']:.1f}+/-{r90['sd']:.1f} ({r90['reached_seeds']}/5)" if r90["mean"] is not None else "N/A"
        log(
            f"{algo:12s} (lr={selected_lr_by_algo[algo]:.2f}) | "
            f"R25={s['acc_r25_mean']:5.2f}+/-{s['acc_r25_inter_seed_sd']:4.2f}% | "
            f"R50={s['acc_r50_mean']:5.2f}+/-{s['acc_r50_inter_seed_sd']:4.2f}% | "
            f"R100={s['acc_r100_mean']:5.2f}+/-{s['acc_r100_inter_seed_sd']:4.2f}% | "
            f"Last20={s['mean_last20_acc_mean']:5.2f}+/-{s['mean_last20_inter_seed_sd']:4.2f}% "
            f"(IntraSD={s['mean_intra_temporal_sd_last20']:4.2f}+/-{s['sd_intra_temporal_sd_last20']:4.2f}%) | "
            f"Loss={s['final_loss_mean']:.4f}+/-{s['final_loss_inter_seed_sd']:.4f} | "
            f"R@85={r85_str} | R@90={r90_str}"
        )

    log("\n--- PAIRED STATISTICAL TESTS (n=5, df=4) ---")
    for metric in ["mean_last20_acc", "final_loss", "rounds_to_90"]:
        log(f"Metric: {metric}")
        for pair_key, st in paired_tests[metric].items():
            if not st["available"]:
                log(f"  {pair_key:24s}: N/A")
            else:
                log(
                    f"  {pair_key:24s}: diff={st['mean_diff']:+.4f}+/-{st['paired_sd']:.4f}, "
                    f"95%CI=[{st['ci95_low']:+.4f}, {st['ci95_high']:+.4f}], "
                    f"t={st['t_stat']:+.3f}, p_t={st['p_value_ttest']:.5g}, "
                    f"p_wilcox={st['p_value_wilcoxon']:.4f}, dz={st['cohens_dz']:+.2f}, "
                    f"wins={st['wins_first']}/{st['wins_second']}/{st['ties']}"
                )

    elapsed = time.time() - t0
    log(f"\nCompute budget: FL mean steps={compute_budget['fl_mean_total_local_steps']} "
        f"(avg {compute_budget['fl_mean_local_steps_per_round']}/rnd, {compute_budget['fl_mean_total_sample_grads']} sample-grads) "
        f"vs Centralized={compute_budget['centralized_total_steps']} steps "
        f"({compute_budget['centralized_total_sample_grads']} sample-grads)")
    log(f"Client staleness: mean={compute_budget['client_staleness_mean_across_seeds']} rounds, "
        f"max={compute_budget['client_staleness_max_overall']} rounds")
    log(f"Completed in {elapsed:.2f}s. Artifacts saved to {out_dir}")

    with open(os.path.join(out_dir, "experiment.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
