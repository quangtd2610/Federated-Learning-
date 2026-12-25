# Federated Learning Benchmark – UCI Handwritten Digits

Thực nghiệm mô phỏng đối chứng không chệch, không rò rỉ dữ liệu và tái lập được trên tập **UCI Handwritten Digits** (`sklearn.datasets.load_digits`), so sánh 5 phương pháp: **FedAvg**, **FedProx**, **SCAFFOLD**, **FedNova**, và **Học tập trung (True-Epoch Centralized SGD)**.

- **Repository:** [https://github.com/quangtd2610/Federated-Learning-](https://github.com/quangtd2610/Federated-Learning-)

---

## 1. Cấu trúc thư mục thực nghiệm

```text
experiments/
├── fl_simulation.py          # Mã nguồn chính chạy kiểm tra bất biến, tuning và benchmark 5 seeds
├── requirements.txt          # Thư viện Python ghim phiên bản kiểm chứng
├── config.json               # Cấu hình chia tập, lưới tuning, môi trường, bất biến và ngân sách tính toán
├── client_partitions.json    # Chỉ số mẫu đầy đủ của train/val/test và phân hoạch từng client
├── results.json              # Chuỗi accuracy/loss 100 vòng, thống kê tổng hợp và kiểm định ghép cặp
├── per_seed_summary.csv      # Bảng tổng hợp kết quả theo từng hạt giống (kèm LR_Used)
├── per_round_metrics.csv     # Trung bình và Inter-Seed SD theo từng vòng t ∈ [1, 100]
└── experiment.log            # Nhật ký stdout đầy đủ của lần chạy kiểm chứng
```

---

## 2. Công thức toán học cài đặt trong `fl_simulation.py`

Dưới lấy mẫu đều không hoàn lại (`|S_t| = m = 8` trên `K = 20` nút, xác suất chọn `m/K`), trọng số mẫu toàn cục `p_k = n_k / N`, và số bước hiệu dụng cố định toàn cục $\bar{\tau}_{\mathrm{eff}} = \sum_{k=1}^K p_k \tau_k$:

- **FedAvg** (tổng hợp Horvitz–Thompson không chệch):
  $$w_{t+1} = w_t + \frac{K}{|S_t|} \sum_{k \in S_t} p_k \left(w_{k, \tau_k}^{(t)} - w_t\right)$$
- **FedProx** (mục tiêu cục bộ có điều chuẩn tiệm cận, tổng hợp như FedAvg):
  $$h_k(w; w_t) = F_k(w) + \frac{\mu}{2}\|w - w_t\|_2^2$$
- **SCAFFOLD** (mở rộng chuẩn hóa bước có trọng số không chệch, Option II):
  $$y_{k,r+1}^{(t)} = y_{k,r}^{(t)} - \eta_L \left(g_k(y_{k,r}^{(t)}) - c_k^{(t)} + c^{(t)}\right), \qquad c_k^{(t+1)} = c_k^{(t)} - c^{(t)} + \frac{1}{\tau_k \eta_L}\left(w_t - y_{k,\tau_k}^{(t)}\right)$$
  $$w_{t+1} = w_t + \eta_G \bar{\tau}_{\mathrm{eff}} \frac{K}{|S_t|} \sum_{k \in S_t} p_k \frac{y_{k, \tau_k}^{(t)} - w_t}{\tau_k}, \qquad c^{(t+1)} = c^{(t)} + \sum_{k \in S_t} p_k \left(c_k^{(t+1)} - c_k^{(t)}\right)$$
- **FedNova** (với $\bar{\tau}_{\mathrm{eff}}$ cố định toàn cục và hệ số Horvitz–Thompson):
  $$d_k^{(t)} = \frac{w_t - w_{k, \tau_k}^{(t)}}{\eta_L \tau_k}, \qquad w_{t+1} = w_t - \eta_G \eta_L \bar{\tau}_{\mathrm{eff}} \frac{K}{|S_t|} \sum_{k \in S_t} p_k d_k^{(t)}$$

### Bất biến toán học đã kiểm chứng khi chạy

| Kiểm tra bất biến | Sai số tối đa |
|---|---:|
| Tổng trọng số kỳ vọng Horvitz–Thompson (`∑ (m/K)(K/m) p_k − 1`) | `0.00e+00` |
| `FedProx(μ = 0) ≡ FedAvg` | `0.00e+00` |
| `FedNova(τ_k đồng đều, η_G = 1) ≡ FedAvg` | `2.22e-16` |
| Bất biến đại số `SCAFFOLD`: `‖c^(t) − ∑ p_k c_k^(t)‖_2` | `1.18e-16` |
| Triệt tiêu kỳ vọng `SCAFFOLD`: `‖τ̄_eff ∑ p_k (c^(t) − c_k^(t))‖_2` | `1.44e-15` |

---

## 3. Thiết lập thực nghiệm

- **Dữ liệu:** UCI Handwritten Digits (`1.797` ảnh `8×8`, `64` đặc trưng chuẩn hóa về `[0, 1]`, `10` lớp).
- **Chia tập phân tầng (`SPLIT_SEED = 2025`):** `1.237` train / `200` val / `360` test (không giao nhau).
- **Tách biệt hạt giống:**
  - `DEV_SEED = 123`: chỉ dùng để dò siêu tham số trên tập validation.
  - `EVAL_SEEDS = [42, 100, 2024, 7, 99]`: 5 hạt giống đánh giá trên tập test (không trùng với `DEV_SEED` hay `SPLIT_SEED`).
- **Mô hình:** MLP (`64 → 64 ReLU → 10 Softmax`), Cross-Entropy loss, `weight_decay = 1e-4`, `batch_size = 16`.
- **Tính bất đồng nhất:** `K = 20` nút, phân hoạch `Dirichlet(α = 0,1)` tối thiểu `12` mẫu/nút (lấy mẫu từ chối tối đa `2.000` lần, **0 fallback** trên cả 6 seeds), `m = 8` nút/vòng, `τ_k ∈ [3, 20]`, `T = 100` vòng, `η_G = 1,0`. Độ lỗi thời trung bình của các nút không tham gia: `2,47` vòng (cực đại `15` vòng).
- **Quét siêu tham số đối xứng (trên tập validation):**
  - `η_L ∈ {0,03; 0,05; 0,08; 0,10; 0,12; 0,15}` quét riêng cho `FedAvg`, `SCAFFOLD`, `FedNova`, `Centralized`.
  - `FedProx` kế thừa `η_L = 0,12` của `FedAvg` và quét `μ ∈ {0,005; 0,01; 0,05; 0,1; 0,2; 0,5}`.
- **Ngân sách tính toán:**
  - **Học tập trung (epoch hoán vị không hoàn lại):** `78` bước tuần tự/epoch, tổng `7.800` bước (`123.700` lượt mẫu).
  - **FL (100 vòng đồng bộ toàn cục):** trung bình `95,7` bước cục bộ song song/vòng, tổng trung bình `9.568,8` bước (`151.344,4` lượt mẫu).

---

## 4. Kết quả thực nghiệm (5 seeds, Mean ± Inter-Seed SD, `ddof=1`)

| Phương pháp | `η_L` (val) | Acc @ V25 | Acc @ V50 | Acc @ V100 | TB 20 vòng cuối ± SD | SD nội run (TB ± SD) | Loss cuối ± SD | Vòng đạt 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FedAvg** | `0,12` | `88,89% ± 2,06%` | `93,56% ± 1,20%` | `96,17% ± 0,36%` | `95,16% ± 0,27%` | `0,79% ± 0,24%` | `0,1609 ± 0,0150` | `18,6 ± 2,3` |
| **FedProx (`μ = 0,01`)** | `0,12` | `88,83% ± 2,16%` | `93,50% ± 1,12%` | `96,22% ± 0,42%` | `95,16% ± 0,26%` | `0,80% ± 0,24%` | `0,1615 ± 0,0150` | `18,6 ± 2,3` |
| **SCAFFOLD** | `0,15`* | `95,50% ± 1,19%` | `97,22% ± 0,39%` | `97,39% ± 0,64%` | `96,86% ± 0,79%` | `0,71% ± 0,78%` | `0,1013 ± 0,0068` | `10,2 ± 1,9` |
| **FedNova** | `0,10` | `87,39% ± 4,38%` | `92,39% ± 3,15%` | `95,33% ± 0,77%` | `94,81% ± 0,71%` | `1,38% ± 0,78%` | `0,1697 ± 0,0181` | `23,6 ± 4,0` |
| **Centralized (Ref.)** | `0,05` | `96,89% ± 0,30%` | `97,33% ± 0,42%` | `97,72% ± 0,36%` | `97,67% ± 0,21%` | `0,25% ± 0,08%` | `0,0877 ± 0,0078` | `3,2 ± 0,4` |

*\*`η_L = 0,15` của SCAFFOLD chạm biên trên của lưới quét validation.*

### Kiểm định ghép cặp (`paired t-test`, `n = 5`, `df = 4`)

| Cặp so sánh | Chỉ số | Hiệu số TB ± Paired SD | 95% CI | `p` (`t`-test) | Thắng/Thua/Hòa |
|---|---|---:|---:|---:|---:|
| `SCAFFOLD − FedAvg` | Mean Last-20 Acc | `+1,70% ± 0,84%` | `[+0,65; +2,74]` | `0,011` | `5/0/0` |
| `SCAFFOLD − FedProx` | Mean Last-20 Acc | `+1,71% ± 0,84%` | `[+0,66; +2,75]` | `0,011` | `5/0/0` |
| `SCAFFOLD − FedNova` | Mean Last-20 Acc | `+2,05% ± 0,63%` | `[+1,27; +2,83]` | `0,002` | `5/0/0` |
| `FedProx − FedAvg` | Mean Last-20 Acc | `−0,01% ± 0,03%` | `[−0,04; +0,03]` | `0,553` | `1/4/0` |
| `FedProx − FedAvg` | Final Loss | `+0,0005 ± 0,0002` | `[+0,0003; +0,0007]` | `0,002` | `5/0/0` |
| `FedNova − FedAvg` | Mean Last-20 Acc | `−0,35% ± 0,56%` | `[−1,05; +0,34]` | `0,232` | `1/4/0` |
| `Centralized − SCAFFOLD` | Mean Last-20 Acc | `+0,81% ± 0,99%` | `[−0,43; +2,04]` | `0,144` | `5/0/0` |
| `SCAFFOLD − FedAvg` | Rounds to 90% | `−8,4 ± 2,6` | `[−11,6; −5,2]` | `0,002` | `0/5/0` |

*Lưu ý:* Với `n = 5` seeds trên một tập chia `train/val/test` cố định, giá trị `p` hai phía nhỏ nhất của kiểm định Wilcoxon là `0,0625`.

---

## 5. Cài đặt và chạy tái lập

**Môi trường kiểm chứng:** `Python 3.14.3` (tương thích `>= 3.10`), `Windows-11-10.0.26300-SP0` 64-bit.

```powershell
pip install -r experiments\requirements.txt
python experiments\fl_simulation.py
```

Thời gian chạy khoảng `45 giây`. Toàn bộ đầu ra trong `experiments/` (`config.json`, `client_partitions.json`, `results.json`, `per_seed_summary.csv`, `per_round_metrics.csv`, `experiment.log`) sẽ được sinh tự động.
