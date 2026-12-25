# -*- coding: utf-8 -*-
"""
Leak-free, objective-consistent, multi-seed Federated Learning benchmark on UCI Handwritten Digits.
Compares FedAvg, FedProx, SCAFFOLD (sample-weighted), FedNova, and Epoch-Matched Centralized SGD.

Key methodological safeguards:
1. Two-stage stratified split: Train (1,237) / Validation (200) / Held-out Test (360), zero overlap.
2. Hyperparameters (eta_L and FedProx mu) selected strictly on Validation set (dev seed 42);
   Held-out Test set is never touched during tuning.
3. All four FL algorithms optimize the exact same sample-weighted global objective:
   F(w) = sum_{k=1}^K (n_k / N) F_k(w).
4. Five independent seeds [42, 100, 2024, 7, 99] report Mean +/- Inter-Seed SD (ddof=1),
   kept strictly separate from Intra-Run Temporal SD across the last 20 rounds.
5. Explicit runtime verification of mathematical invariants (FedNova==FedAvg for equal tau_k,
   FedProx(mu=0)==FedAvg, and SCAFFOLD control-variate invariant ||c - sum p_k c_k|| < 1e-10).
"""
import csv
import json
import math
import os
import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

DEV_SEED = 42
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


def partition_dirichlet_non_iid(y, num_clients=20, alpha=0.1, min_samples=12, seed=DEV_SEED):
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(y))

    client_indices = [[] for _ in range(num_clients)]
    for _ in range(100):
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
            return [np.array(ci, dtype=int) for ci in client_indices]

    # Deterministic fallback if any client fell below min_samples
    for k in range(num_clients):
        while len(client_indices[k]) < min_samples:
            largest = int(np.argmax([len(ci) for ci in client_indices]))
            client_indices[k].append(client_indices[largest].pop())
    for k in range(num_clients):
        rng.shuffle(client_indices[k])
    return [np.array(ci, dtype=int) for ci in client_indices]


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
):
    """Epoch-matched centralized SGD reference (1 full pass = ceil(N/B) steps per round)."""
    rng = np.random.default_rng(seed + 999)
    params = init_params(seed=seed)
    steps_per_round = math.ceil(len(X_train) / batch_size)
    accs, losses = [], []

    for _ in range(rounds):
        for _ in range(steps_per_round):
            idx = get_batch_indices(len(X_train), batch_size, rng)
            grads = compute_grads(params, X_train[idx], y_train[idx], weight_decay=weight_decay)
            for i in range(len(params)):
                params[i] -= lr * grads[i]
        loss, acc = forward_eval(params, X_eval, y_eval)
        assert math.isfinite(loss), "Centralized loss became non-finite"
        losses.append(loss)
        accs.append(acc)

    return {"acc": accs, "loss": losses, "steps_per_round": steps_per_round}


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
):
    rng = np.random.default_rng(seed + 100)
    num_clients = len(client_splits)
    n_k = np.array([len(s) for s in client_splits], dtype=np.float64)
    N_total = float(np.sum(n_k))
    p_k_global = n_k / N_total

    w_global = init_params(seed=seed)
    c_global = zeros_like(w_global)
    c_locals = [zeros_like(w_global) for _ in range(num_clients)]

    accs, losses = [], []
    max_invariant_err = 0.0

    for t in range(rounds):
        S_t = selected_schedule[t]
        n_St = float(np.sum(n_k[S_t]))

        if algo_name in ("FedAvg", "FedProx"):
            acc_weights = zeros_like(w_global)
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
                p_tilde = n_k[k] / n_St
                for i in range(len(w_global)):
                    acc_weights[i] += p_tilde * w_local[i]
            w_global = acc_weights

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
                c_k_new = zeros_like(w_global)
                p_tilde = n_k[k] / n_St
                p_glob = p_k_global[k]
                for i in range(len(w_global)):
                    c_k_new[i] = c_k[i] - c_global[i] + (w_global[i] - w_local[i]) / (steps * lr)
                    delta_w_weighted[i] += p_tilde * (w_local[i] - w_global[i])
                    delta_c_weighted[i] += p_glob * (c_k_new[i] - c_k[i])
                c_locals[k] = c_k_new
            for i in range(len(w_global)):
                w_global[i] += eta_g * delta_w_weighted[i]
                c_global[i] += delta_c_weighted[i]

            if check_scaffold_invariant:
                expected_c = zeros_like(w_global)
                for k in range(num_clients):
                    for i in range(len(w_global)):
                        expected_c[i] += p_k_global[k] * c_locals[k][i]
                inv_err = math.sqrt(sum(float(np.sum((c_global[i] - expected_c[i]) ** 2)) for i in range(len(w_global))))
                max_invariant_err = max(max_invariant_err, inv_err)
                assert inv_err < 1e-10, f"SCAFFOLD invariant violated at round {t}: err={inv_err}"

        elif algo_name == "FedNova":
            tau_eff = 0.0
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
                p_tilde = n_k[k] / n_St
                tau_eff += p_tilde * steps
                for i in range(len(w_global)):
                    d_k = (w_global[i] - w_local[i]) / (lr * steps)
                    norm_delta_sum[i] += p_tilde * d_k
            for i in range(len(w_global)):
                w_global[i] -= eta_g * lr * tau_eff * norm_delta_sum[i]

        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")

        loss, acc = forward_eval(w_global, X_eval, y_eval)
        assert math.isfinite(loss), f"{algo_name} loss became non-finite at round {t}"
        losses.append(loss)
        accs.append(acc)

    return {
        "acc": accs,
        "loss": losses,
        "final_params": w_global,
        "max_scaffold_invariant_err": max_invariant_err,
    }


def verify_mathematical_invariants(X_train, y_train, X_val, y_val, client_splits, selected_schedule):
    """Sanity assertions ensuring exact algebraic equivalence under degenerate special cases."""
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

    print(
        f"[INVARIANTS VERIFIED] FedNova(equal tau)==FedAvg max_diff={diff_nova:.2e}; "
        f"FedProx(mu=0)==FedAvg max_diff={diff_prox0:.2e}"
    )


def summarize_single_run(hist):
    accs = np.array(hist["acc"], dtype=np.float64)
    losses = np.array(hist["loss"], dtype=np.float64)

    def first_round_reaching(target):
        idx = np.where(accs >= target)[0]
        return int(idx[0] + 1) if len(idx) > 0 else None

    return {
        "acc_r25": round(float(accs[24]), 4),
        "acc_r50": round(float(accs[49]), 4),
        "acc_r100": round(float(accs[-1]), 4),
        "best_acc": round(float(np.max(accs)), 4),
        "mean_last20_acc": round(float(np.mean(accs[-20:])), 4),
        "intra_temporal_sd_last20": round(float(np.std(accs[-20:], ddof=1)), 4),
        "final_loss": round(float(losses[-1]), 4),
        "rounds_to_80": first_round_reaching(80.0),
        "rounds_to_85": first_round_reaching(85.0),
        "rounds_to_90": first_round_reaching(90.0),
    }


def aggregate_across_seeds(per_seed_runs):
    accs_mat = np.array([r["acc"] for r in per_seed_runs], dtype=np.float64)
    losses_mat = np.array([r["loss"] for r in per_seed_runs], dtype=np.float64)
    sums = [r["summary"] for r in per_seed_runs]

    def mean_sd(vals):
        arr = np.array(vals, dtype=np.float64)
        return round(float(np.mean(arr)), 2), round(float(np.std(arr, ddof=1)), 2)

    def round_reach_stats(key):
        vals = [s[key] for s in sums if s[key] is not None]
        if not vals:
            return {"mean": None, "sd": None, "reached_seeds": 0}
        return {
            "mean": round(float(np.mean(vals)), 1),
            "sd": round(float(np.std(vals, ddof=1)), 1) if len(vals) > 1 else 0.0,
            "reached_seeds": len(vals),
        }

    r25_m, r25_s = mean_sd([s["acc_r25"] for s in sums])
    r50_m, r50_s = mean_sd([s["acc_r50"] for s in sums])
    r100_m, r100_s = mean_sd([s["acc_r100"] for s in sums])
    l20_m, l20_s = mean_sd([s["mean_last20_acc"] for s in sums])
    intra_sd_m, intra_sd_s = mean_sd([s["intra_temporal_sd_last20"] for s in sums])
    loss_vals = np.array([s["final_loss"] for s in sums], dtype=np.float64)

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
            "final_loss_mean": round(float(np.mean(loss_vals)), 4),
            "final_loss_inter_seed_sd": round(float(np.std(loss_vals, ddof=1)), 4),
            "rounds_to_85": round_reach_stats("rounds_to_85"),
            "rounds_to_90": round_reach_stats("rounds_to_90"),
        },
    }


def main():
    t0 = time.time()
    digits = load_digits()
    X = digits.data.astype(np.float64) / 16.0
    y = digits.target.astype(int)

    all_idx = np.arange(len(y))
    dev_idx, test_idx = train_test_split(all_idx, test_size=360, stratify=y, random_state=DEV_SEED)
    train_idx, val_idx = train_test_split(dev_idx, test_size=200, stratify=y[dev_idx], random_state=DEV_SEED)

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

    print("=" * 72)
    print("LEAK-FREE MULTI-SEED FEDERATED LEARNING BENCHMARK ON UCI DIGITS")
    print("=" * 72)
    print(f"Split sizes: total={len(y)}, train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # Validation-only setup on DEV_SEED=42
    dev_splits = partition_dirichlet_non_iid(y_train, num_clients=num_clients, alpha=0.1, min_samples=12, seed=DEV_SEED)
    dev_rng = np.random.default_rng(DEV_SEED)
    dev_tau_k = dev_rng.integers(3, 21, size=num_clients).tolist()
    dev_schedule = [dev_rng.choice(num_clients, size=m_per_round, replace=False).tolist() for _ in range(rounds)]

    verify_mathematical_invariants(X_train, y_train, X_val, y_val, dev_splits, dev_schedule)

    # Validation-only sweep for local learning rate eta_L
    lr_candidates = [0.05, 0.08, 0.10]
    lr_val_results = {}
    best_lr = lr_candidates[0]
    best_lr_score = -1.0
    for lr_cand in lr_candidates:
        h_val = run_federated(
            "FedAvg", X_train, y_train, X_val, y_val, dev_splits, dev_tau_k, dev_schedule,
            rounds=rounds, lr=lr_cand, batch_size=batch_size, weight_decay=weight_decay, seed=DEV_SEED
        )
        score = float(np.mean(h_val["acc"][-20:]))
        lr_val_results[str(lr_cand)] = round(score, 2)
        if score > best_lr_score:
            best_lr_score = score
            best_lr = lr_cand
    print(f"[VAL-ONLY LR TUNING (seed={DEV_SEED})] candidates={lr_val_results} -> selected eta_L={best_lr}")

    # Validation-only sweep for FedProx mu
    mu_candidates = [0.01, 0.05, 0.1, 0.2, 0.5]
    mu_val_results = {}
    best_mu = mu_candidates[0]
    best_mu_score = -1.0
    for mu_cand in mu_candidates:
        h_val = run_federated(
            "FedProx", X_train, y_train, X_val, y_val, dev_splits, dev_tau_k, dev_schedule,
            rounds=rounds, lr=best_lr, mu=mu_cand, batch_size=batch_size, weight_decay=weight_decay, seed=DEV_SEED
        )
        score = float(np.mean(h_val["acc"][-20:]))
        mu_val_results[str(mu_cand)] = round(score, 2)
        if score > best_mu_score:
            best_mu_score = score
            best_mu = mu_cand
    print(f"[VAL-ONLY MU TUNING (seed={DEV_SEED})] candidates={mu_val_results} -> selected mu={best_mu}")

    # Evaluate all 5 independent seeds on held-out Test set
    algos = ["FedAvg", "FedProx", "SCAFFOLD", "FedNova", "Centralized"]
    per_seed_records = {a: [] for a in algos}
    seed_metadata = {}
    max_scaffold_err_overall = 0.0

    for seed in EVAL_SEEDS:
        splits = partition_dirichlet_non_iid(y_train, num_clients=num_clients, alpha=0.1, min_samples=12, seed=seed)
        rng = np.random.default_rng(seed)
        tau_k = rng.integers(3, 21, size=num_clients).tolist()
        schedule = [rng.choice(num_clients, size=m_per_round, replace=False).tolist() for _ in range(rounds)]
        sizes = [int(len(s)) for s in splits]
        seed_metadata[str(seed)] = {
            "client_sample_sizes": sizes,
            "min_client_samples": min(sizes),
            "max_client_samples": max(sizes),
            "tau_k_per_client": tau_k,
            "tau_k_mean": round(float(np.mean(tau_k)), 2),
        }

        for algo in ["FedAvg", "FedProx", "SCAFFOLD", "FedNova"]:
            res_run = run_federated(
                algo, X_train, y_train, X_test, y_test, splits, tau_k, schedule,
                rounds=rounds, lr=best_lr, eta_g=1.0, mu=best_mu,
                batch_size=batch_size, weight_decay=weight_decay, seed=seed,
                check_scaffold_invariant=True,
            )
            if algo == "SCAFFOLD":
                max_scaffold_err_overall = max(max_scaffold_err_overall, res_run["max_scaffold_invariant_err"])
            summ = summarize_single_run(res_run)
            per_seed_records[algo].append({
                "seed": seed,
                "acc": [round(float(v), 4) for v in res_run["acc"]],
                "loss": [round(float(v), 5) for v in res_run["loss"]],
                "summary": summ,
            })

        cent_run = run_centralized(
            X_train, y_train, X_test, y_test,
            rounds=rounds, lr=best_lr, batch_size=batch_size, weight_decay=weight_decay, seed=seed
        )
        per_seed_records["Centralized"].append({
            "seed": seed,
            "acc": [round(float(v), 4) for v in cent_run["acc"]],
            "loss": [round(float(v), 5) for v in cent_run["loss"]],
            "summary": summarize_single_run(cent_run),
        })

    print(f"[SCAFFOLD INVARIANT] max ||c^(t) - sum p_k c_k^(t)||_2 across all seeds/rounds = {max_scaffold_err_overall:.2e}")

    aggregated = {algo: aggregate_across_seeds(per_seed_records[algo]) for algo in algos}

    config = {
        "dataset": "UCI Handwritten Digits (sklearn.datasets.load_digits)",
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
        "rounds": rounds,
        "dirichlet_alpha": 0.1,
        "min_samples_per_client": 12,
        "tau_k_range": [3, 20],
        "batch_size": batch_size,
        "centralized_steps_per_epoch": math.ceil(len(train_idx) / batch_size),
        "dev_seed_for_tuning": DEV_SEED,
        "eval_seeds": EVAL_SEEDS,
        "validation_lr_sweep": lr_val_results,
        "selected_local_lr": best_lr,
        "global_lr_eta_g": 1.0,
        "validation_mu_sweep": mu_val_results,
        "selected_fedprox_mu": best_mu,
        "seed_partitions": seed_metadata,
        "max_scaffold_invariant_error": max_scaffold_err_overall,
    }

    output = {
        "config": config,
        "aggregated": aggregated,
        "per_seed": per_seed_records,
    }

    out_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Export per_seed_summary.csv
    with open(os.path.join(out_dir, "per_seed_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Algorithm", "Seed", "Acc_R25", "Acc_R50", "Acc_R100", "Best_Acc",
            "Mean_Last20_Acc", "Intra_Temporal_SD_Last20", "Final_Loss",
            "Rounds_to_80", "Rounds_to_85", "Rounds_to_90",
        ])
        for algo in algos:
            for rec in per_seed_records[algo]:
                s = rec["summary"]
                writer.writerow([
                    algo, rec["seed"], s["acc_r25"], s["acc_r50"], s["acc_r100"], s["best_acc"],
                    s["mean_last20_acc"], s["intra_temporal_sd_last20"], s["final_loss"],
                    s["rounds_to_80"], s["rounds_to_85"], s["rounds_to_90"],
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

    print("\n--- HELD-OUT TEST SUMMARY ACROSS 5 SEEDS (MEAN +/- INTER-SEED SD) ---")
    for algo in algos:
        s = aggregated[algo]["summary"]
        r85 = s["rounds_to_85"]
        r90 = s["rounds_to_90"]
        r85_str = f"{r85['mean']:.1f} ({r85['reached_seeds']}/5)" if r85["mean"] is not None else "N/A"
        r90_str = f"{r90['mean']:.1f} ({r90['reached_seeds']}/5)" if r90["mean"] is not None else "N/A"
        print(
            f"{algo:12s} | R25={s['acc_r25_mean']:5.2f}+/-{s['acc_r25_inter_seed_sd']:4.2f}% "
            f"| R50={s['acc_r50_mean']:5.2f}+/-{s['acc_r50_inter_seed_sd']:4.2f}% "
            f"| R100={s['acc_r100_mean']:5.2f}+/-{s['acc_r100_inter_seed_sd']:4.2f}% "
            f"| Last20={s['mean_last20_acc_mean']:5.2f}+/-{s['mean_last20_inter_seed_sd']:4.2f}% "
            f"(TemporalSD={s['mean_intra_temporal_sd_last20']:4.2f}%) "
            f"| Loss={s['final_loss_mean']:.4f}+/-{s['final_loss_inter_seed_sd']:.4f} "
            f"| R@85={r85_str} | R@90={r90_str}"
        )
    print(f"\nCompleted in {time.time() - t0:.2f}s. Artifacts saved to {out_dir}")


if __name__ == "__main__":
    main()
