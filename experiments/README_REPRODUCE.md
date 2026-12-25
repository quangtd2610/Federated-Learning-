# Hướng dẫn tái lập thực nghiệm mô phỏng UCI Digits

Kho mã nguồn và dữ liệu cấu hình công khai: https://github.com/quangtd2610/Federated-Learning-

## 1. Môi trường và thư viện yêu cầu
- **Python:** `3.14.3` (tương thích Python >= 3.10)
- **Hệ điều hành kiểm chứng:** `Windows-11-10.0.26300-SP0` (64-bit)
- **Thư viện ghim phiên bản:** xem `experiments/requirements.txt`:
  - `numpy==2.4.3`
  - `scikit-learn==1.9.0`
  - `scipy==1.17.1`
  - `matplotlib==3.10.8`
  - `python-docx==1.2.0`
  - `Pillow==12.1.1`

Cài đặt nhanh:
```powershell
pip install -r experiments\requirements.txt
```

## 2. Lệnh tái lập nguyên trạng
Từ thư mục gốc của dự án:
```powershell
python experiments\fl_simulation.py
python scripts\generate_figures.py
python scripts\generate_ref_csv.py
python scripts\build_docx.py
python scripts\verify_deliverables.py
```

Kết quả đầu ra trong `experiments/`:
- `config.json`: Cấu hình chia dữ liệu, phiên bản môi trường, lưới siêu tham số đối xứng trên tập validation, hạt giống tách biệt, ngân sách tính toán và sai số bất biến.
- `client_partitions.json`: Danh sách đầy đủ chỉ số mẫu của `train/val/test`, phân hoạch dev và 5 phân hoạch đánh giá.
- `results.json`: Chuỗi accuracy/loss theo vòng của từng seed (`42, 100, 2024, 7, 99`), thống kê tổng hợp tính trực tiếp từ số liệu chưa làm tròn (`Mean ± Inter-Seed SD`, `ddof=1`), và bảng kiểm định ghép cặp (`paired_tests`).
- `per_seed_summary.csv`: Bảng tổng hợp các chỉ số (kèm `LR_Used`) cho từng hạt giống độc lập.
- `per_round_metrics.csv`: Chuỗi trung bình và độ lệch chuẩn liên hạt giống theo từng vòng $t \in [1, 100]$.
- `experiment.log`: Nhật ký thực thi stdout của lần chạy kiểm chứng.

## 3. Các cải tiến toán học và phương pháp luận
1. **Tách biệt tuyệt đối 3 nhóm hạt giống:** `SPLIT_SEED = 2025` (chia phân tầng `1.237` train / `200` val / `360` test), `DEV_SEED = 123` (chỉ dùng quét siêu tham số trên tập validation), và `EVAL_SEEDS = [42, 100, 2024, 7, 99]` (5 hạt giống kiểm thử độc lập, không chồng chéo với dev/split seed).
2. **Phân hoạch Dirichlet($\alpha = 0{,}1$) sạch, không fallback:** Tối đa `2.000` lần lấy mẫu từ chối (tất cả 6 hạt giống đều thỏa `min_samples >= 12` ngay trong 4–82 lần thử, `fallback = False`).
3. **Tổng hợp không chệch Horvitz–Thompson dưới lấy mẫu đều không hoàn lại ($m = 8 / K = 20$):**
   - **FedAvg / FedProx:** $w_{t+1} = w_t + \frac{K}{|S_t|}\sum_{k \in S_t} p_k (w_{k,\tau_k}^{(t)} - w_t)$ (đảm bảo $\mathbb{E}_{S_t}[w_{t+1}] = \sum_k p_k w_{k,\tau_k}^{(t)}$, sai số tổng trọng số `0.00e+00`).
   - **SCAFFOLD (mở rộng chuẩn hóa bước có trọng số):** Dùng $\bar{\tau}_{\mathrm{eff}} = \sum_{k=1}^K p_k \tau_k$ cố định toàn cục, bảo toàn đồng thời bất biến đại số $c^{(t)} = \sum_k p_k c_k^{(t)}$ (`1.18e-16`) và tính triệt tiêu kỳ vọng bằng 0 của biến kiểm soát (`1.44e-15`).
   - **FedNova:** Dùng $\bar{\tau}_{\mathrm{eff}} = \sum_{k=1}^K p_k \tau_k$ cố định toàn cục kết hợp trọng số $\frac{K}{|S_t|} p_k$ (loại bỏ tương quan giữa $\tau_{\mathrm{eff}}$ và $S_t$).
4. **Epoch thực cho học tập trung:** Hoán vị toàn bộ `1.237` mẫu huấn luyện không hoàn lại mỗi epoch (`78` bước tuần tự/epoch).
5. **Quét siêu tham số đối xứng trên tập kiểm định:** Quét cùng lưới $\eta_L \in \{0{,}03;\; 0{,}05;\; 0{,}08;\; 0{,}10;\; 0{,}12;\; 0{,}15\}$ riêng cho từng thuật toán (`FedAvg`, `SCAFFOLD`, `FedNova`, `Centralized`); `FedProx` kế thừa $\eta_L$ của `FedAvg` để cô lập tác động của $\mu \in \{0{,}005;\; 0{,}01;\; 0{,}05;\; 0{,}1;\; 0{,}2;\; 0{,}5\}$.
6. **Chống làm tròn kép và kiểm định thống kê ghép cặp:** Trung bình/SD liên hạt giống được tính trực tiếp từ mảng số thực chưa làm tròn; `results.json` tích hợp `paired t-test`, khoảng tin cậy 95% Student-$t$, kiểm định Wilcoxon signed-rank và Cohen's $d_z$.
