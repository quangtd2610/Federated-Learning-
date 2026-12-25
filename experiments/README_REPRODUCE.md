# Hướng dẫn tái lập thực nghiệm mô phỏng UCI Digits

## 1. Môi trường và thư viện yêu cầu
- Python >= 3.10 (đã chạy kiểm chứng trên Python 3.14.3, Windows 64-bit)
- `numpy`
- `scikit-learn` (cung cấp `load_digits` và `train_test_split`)

## 2. Lệnh tái lập nguyên trạng
Từ thư mục gốc của dự án:
```powershell
python experiments\fl_simulation.py
```
Kết quả đầu ra sẽ tự động sinh/cập nhật:
- `experiments/config.json`: Toàn bộ cấu hình chia dữ liệu, siêu tham số quét trên tập validation, hạt giống và phân hoạch từng client.
- `experiments/results.json`: Chuỗi accuracy/loss theo từng vòng của từng seed (`42, 100, 2024, 7, 99`) và thống kê tổng hợp Mean ± Inter-Seed SD (`ddof=1`).
- `experiments/per_seed_summary.csv`: Bảng tổng hợp các chỉ số cho từng hạt giống độc lập.
- `experiments/per_round_metrics.csv`: Chuỗi trung bình và độ lệch chuẩn liên hạt giống theo từng vòng $t \in [1, 100]$.
- `experiments/experiment.log`: Nhật ký thực thi stdout của lần chạy kiểm chứng.

## 3. Các cải tiến phương pháp luận so với bản trước
1. **Chống rò rỉ dữ liệu (Zero Test-Set Leakage):** Dữ liệu UCI Digits (1.797 mẫu) được chia phân tầng hai bước thành Tập huấn luyện (`1.237` mẫu), Tập kiểm định (`200` mẫu) và Tập kiểm thử độc lập (`360` mẫu). Toàn bộ quá trình chọn tốc độ học $\eta_L \in \{0{,}05; 0{,}08; 0{,}10\}$ và hệ số điều chuẩn FedProx $\mu \in \{0{,}01; 0{,}05; 0{,}1; 0{,}2; 0{,}5\}$ chỉ sử dụng Tập kiểm định trên seed phát triển `42`.
2. **Đồng nhất hàm mục tiêu toàn cục:** Cả bốn thuật toán liên kết (FedAvg, FedProx, SCAFFOLD, FedNova) đều tối ưu cùng hàm mục tiêu có trọng số mẫu $F(w) = \sum_{k=1}^K (n_k/N) F_k(w)$. Phiên bản SCAFFOLD có trọng số duy trì chính xác bất biến $c^{(t)} = \sum_{k=1}^K (n_k/N) c_k^{(t)}$ (sai số tối đa kiểm chứng thực tế: `1.17e-16`).
3. **Đường tham chiếu tập trung đồng mức epoch:** Học tập trung dùng cùng `batch_size = 16`, cùng `weight_decay = 1e-4`, cùng khởi tạo $w_0$ và chạy $\lceil 1237/16 \rceil = 78$ bước SGD mỗi mốc đánh giá (tương đương 1 epoch trên toàn tập huấn luyện).
4. **Đánh giá đa hạt giống (5 seeds) và tách bạch hai loại độ lệch chuẩn:** Báo cáo tách biệt **Độ lệch chuẩn liên hạt giống (Inter-Seed SD, `ddof=1` qua 5 seed)** và **Độ dao động theo thời gian trong 20 vòng cuối (Intra-Run Temporal SD)**.
