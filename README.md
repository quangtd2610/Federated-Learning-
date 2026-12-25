# Học Liên Kết (Federated Learning): Nền Tảng Toán Học, Thách Thức Kỹ Thuật và Các Ứng Dụng Hiện Đại

> **Federated Learning: Mathematical Foundations, Technical Challenges, and Modern Applications**

Kho lưu trữ chính thức chứa báo cáo tiểu luận hoàn chỉnh (DOCX & PDF), mã nguồn mô phỏng thực nghiệm tái lập được trên tập dữ liệu **UCI Handwritten Digits**, toàn bộ hình vẽ/ảnh phương trình độ phân giải cao và bảng kiểm chứng **31 tài liệu tham khảo** chuẩn IEEE.

- **Đơn vị:** Khoa Công nghệ Thông tin – Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội (UET-VNU)
- **Học phần:** Các vấn đề hiện đại trong Khoa học Máy tính
- **Giảng viên hướng dẫn:** GS. TS. Nguyễn Thanh Thủy
- **Sinh viên thực hiện:** Trần Đức Quang – `24021610`
- **Năm thực hiện:** 2026
- **Kho mã nguồn & dữ liệu:** [https://github.com/quangtd2610/Federated-Learning-](https://github.com/quangtd2610/Federated-Learning-)

---

## 1. Cấu trúc thư mục

```text
tieu_luan_fl_hoan_chinh/
├── README.md                          # Tài liệu hướng dẫn tổng quan (tệp này)
├── Federated_Learning_Final.docx      # Báo cáo tiểu luận chính thức (Word, đã cập nhật mục lục)
├── Federated_Learning_Final.pdf       # Báo cáo tiểu luận chính thức (PDF xuất từ Word)
├── Reference_Verification.csv         # Bảng đối chiếu và kiểm chứng 31 tài liệu tham khảo chính
│
├── experiments/                       # Mã nguồn, cấu hình và kết quả thực nghiệm 5 hạt giống
│   ├── fl_simulation.py               # Mô phỏng không chệch (FedAvg, FedProx, SCAFFOLD, FedNova, Centralized)
│   ├── requirements.txt               # Danh sách thư viện ghim phiên bản kiểm chứng
│   ├── README_REPRODUCE.md            # Ghi chú chi tiết phương pháp tái lập thực nghiệm
│   ├── config.json                    # Cấu hình chia tập, lưới tuning, môi trường, bất biến và ngân sách tính toán
│   ├── client_partitions.json         # Chỉ số mẫu chi tiết của train/val/test và phân hoạch từng client
│   ├── results.json                   # Chuỗi metric theo vòng, thống kê tổng hợp và kiểm định ghép cặp
│   ├── per_seed_summary.csv           # Bảng tổng hợp kết quả theo từng hạt giống độc lập
│   ├── per_round_metrics.csv          # Trung bình và độ lệch chuẩn liên hạt giống theo vòng t ∈ [1, 100]
│   └── experiment.log                 # Nhật ký stdout đầy đủ của lần chạy kiểm chứng
│
├── scripts/                           # Script tự động sinh biểu đồ, CSV, báo cáo và kiểm tra QA
│   ├── essay_content.py               # Metadata, tóm tắt song ngữ, danh mục hình/bảng và 31 tài liệu IEEE
│   ├── generate_figures.py            # Vẽ 5 hình minh họa 300-DPI và 13 ảnh phương trình PNG
│   ├── generate_ref_csv.py            # Xuất bảng kiểm chứng tài liệu tham khảo Reference_Verification.csv
│   ├── build_docx.py                  # Dựng báo cáo Federated_Learning_Final.docx động từ results.json
│   ├── export_word_pdf.ps1            # Cập nhật mục lục Word COM và xuất Federated_Learning_Final.pdf
│   ├── verify_deliverables.py         # Kiểm thử QA tự động toàn bộ trích dẫn, công thức, số liệu và ghi chú
│   ├── build_latex.py                 # [Lưu trữ cũ - không dùng cho bản cuối]
│   ├── build_pdf.py                   # [Lưu trữ cũ - không dùng cho bản cuối]
│   └── build_slides.py                # [Script slide trình bày phụ trợ]
│
├── figures/                           # 5 hình vẽ 300-DPI dùng trong báo cáo
│   ├── fig1_fl_loop.png               # Vòng lặp điều phối 5 bước trong FL đồng bộ
│   ├── fig2_fl_taxonomy.png           # Phân loại HFL, VFL và FTL
│   ├── fig3_client_drift.png          # Mô phỏng hình học 1 vòng trên hàm bậc hai Non-IID (τ = 6)
│   ├── fig4_exp_benchmark.png         # Biểu đồ kết quả thực nghiệm 5 hạt giống trên UCI Digits
│   └── fig5_threat_defense.png        # Bề mặt tấn công, phòng vệ đa tầng và xung đột SecAgg–Byzantine
│
├── equations/                         # 13 ảnh công thức toán học (eq1.png – eq13.png, 300-DPI)
│
├── latex/                             # [Lưu trữ cũ] Bản nháp LaTeX trước đó (không đồng bộ bản DOCX/PDF cuối)
└── essay_print.html                   # [Lưu trữ cũ] Bản nháp HTML trước đó (không đồng bộ bản DOCX/PDF cuối)
```

> **Lưu ý về phiên bản:** Bản báo cáo chính thức hiện hành là **`Federated_Learning_Final.docx`** và **`Federated_Learning_Final.pdf`** (được sinh trực tiếp từ `scripts/build_docx.py`, `scripts/essay_content.py` và `experiments/results.json`). Các tệp cũ (`latex/`, `essay_print.html`, `scripts/build_latex.py`, `scripts/build_pdf.py`) được giữ lại để lưu trữ lịch sử và **không** được dùng trong quy trình xuất bản cuối.

---

## 2. Điểm nổi bật về toán học và phương pháp luận

Toàn bộ công thức trong báo cáo (Chương 2, 4, 6) và mã nguồn `experiments/fl_simulation.py` được **đồng nhất 100%** dưới chế độ lấy mẫu đều không hoàn lại (`|S_t| = m = 8` trên `K = 20` nút, xác suất chọn `m/K`, trọng số mẫu toàn cục `p_k = n_k / N`, số bước hiệu dụng cố định toàn cục $\bar{\tau}_{\mathrm{eff}} = \sum_{k=1}^K p_k \tau_k$):

- **FedAvg – Công thức (4) (Horvitz–Thompson không chệch):**
  $$w_{t+1} = w_t + \frac{K}{|S_t|} \sum_{k \in S_t} p_k \left(w_{k, \tau_k}^{(t)} - w_t\right)$$
  Loại bỏ hoàn toàn độ chệch ước lượng tỷ số Hájek ($\tilde{p}_k^{(t)} = n_k / n_{S_t}$) khi kích thước dữ liệu `n_k` chênh lệch mạnh.
- **FedProx – Công thức (5):** Bổ sung số hạng tiệm cận $\frac{\mu}{2}\|w - w_t\|_2^2$, định nghĩa tường minh nghiệm $\gamma_k$-xấp xỉ và điều kiện $\mu$; khi `μ = 0` trùng khớp tuyệt đối với `FedAvg`.
- **SCAFFOLD – Công thức (6)–(8) (mở rộng chuẩn hóa bước có trọng số không chệch):**
  $$w_{t+1} = w_t + \eta_G \bar{\tau}_{\mathrm{eff}} \frac{K}{|S_t|} \sum_{k \in S_t} p_k \frac{y_{k, \tau_k}^{(t)} - w_t}{\tau_k}, \qquad c^{(t+1)} = c^{(t)} + \sum_{k \in S_t} p_k \left(c_k^{(t+1)} - c_k^{(t)}\right)$$
  Bảo toàn đồng thời bất biến đại số $c^{(t)} = \sum_k p_k c_k^{(t)}$ và kỳ vọng triệt tiêu biến kiểm soát bằng `0` ngay cả khi `τ_k` không đồng đều và tham gia bán phần; rút gọn đúng về bài gốc Karimireddy et al. (ICML 2020) khi `p_k = 1/K, τ_k ≡ τ`.
- **FedNova – Công thức (10)–(11):** Cố định $\bar{\tau}_{\mathrm{eff}} = \sum_{k=1}^K p_k \tau_k$ độc lập với tập mẫu `S_t` kết hợp hệ số Horvitz–Thompson `K/|S_t|`, tránh tái tạo tương quan dương với `τ_k` dưới tham gia bán phần.
- **User-Level Central DP-FedAvg – Công thức (13):** Phân biệt rõ với DP-SGD mức bản ghi (Abadi et al., 2016) và NbAFL cộng nhiễu phía client (Wei et al., 2020); dùng trọng số đều `1/|S_t|` với độ nhạy cố định `C/|S_t|` theo McMahan et al. (ICLR 2018).

### Bất biến toán học được kiểm chứng tự động khi chạy thực nghiệm

| Kiểm tra bất biến | Giá trị sai số tối đa | Trạng thái |
|---|---:|---|
| Tổng trọng số kỳ vọng Horvitz–Thompson (`∑ (m/K)(K/m) p_k − 1`) | `0.00e+00` | Đạt |
| `FedProx(μ = 0) ≡ FedAvg` | `0.00e+00` | Đạt |
| `FedNova(τ_k đồng đều, η_G = 1) ≡ FedAvg` | `2.22e-16` | Đạt |
| Bất biến đại số `SCAFFOLD`: `‖c^(t) − ∑ p_k c_k^(t)‖_2` | `1.18e-16` | Đạt |
| Triệt tiêu kỳ vọng `SCAFFOLD`: `‖τ̄_eff ∑ p_k (c^(t) − c_k^(t))‖_2` | `1.44e-15` | Đạt |

---

## 3. Thiết kế thực nghiệm và tóm tắt kết quả (5 hạt giống)

- **Dữ liệu:** UCI Handwritten Digits (`sklearn.datasets.load_digits`, `1.797` mẫu, `64` đặc trưng chuẩn hóa về `[0, 1]`, `10` lớp).
- **Tách biệt 3 nhóm hạt giống:** `SPLIT_SEED = 2025` (chia phân tầng `1.237` train / `200` val / `360` test), `DEV_SEED = 123` (chỉ dò siêu tham số trên validation), `EVAL_SEEDS = [42, 100, 2024, 7, 99]` (hoàn toàn không giao với giai đoạn phát triển).
- **Thiết lập FL:** `K = 20` nút, Dirichlet(`α = 0,1`, tối thiểu `12` mẫu/nút — **0 fallback** trên cả 6 hạt giống), `m = 8` nút/vòng, `τ_k ∈ [3, 20]`, `batch_size = 16`, `weight_decay = 1e-4`, `T = 100` vòng, `η_G = 1,0`.
- **Quét siêu tham số đối xứng (trên tập validation):** cùng lưới `η_L ∈ {0,03; 0,05; 0,08; 0,10; 0,12; 0,15}` cho `FedAvg`, `SCAFFOLD`, `FedNova`, `Centralized`; `FedProx` kế thừa `η_L` của `FedAvg` và quét `μ ∈ {0,005; 0,01; 0,05; 0,1; 0,2; 0,5}`.
- **Ngân sách tính toán:** Học tập trung chạy epoch hoán vị thực không hoàn lại (`78` bước tuần tự/epoch, tổng `7.800` bước / `123.700` lượt mẫu); FL chạy `100` vòng đồng bộ toàn cục (trung bình `95,7` bước cục bộ song song/vòng, tổng trung bình `9.568,8` bước / `151.344,4` lượt mẫu).

### Kết quả trên tập kiểm thử độc lập (Mean ± Inter-Seed SD, `ddof=1`, `n = 5`)

| Phương pháp | `η_L` (val) | Acc @ V25 | Acc @ V50 | Acc @ V100 | TB 20 vòng cuối ± SD | SD nội run (TB ± SD) | Loss cuối ± SD | Vòng đạt 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FedAvg không chệch** | `0,12` | `88,89% ± 2,06%` | `93,56% ± 1,20%` | `96,17% ± 0,36%` | `95,16% ± 0,27%` | `0,79% ± 0,24%` | `0,1609 ± 0,0150` | `18,6 ± 2,3` |
| **FedProx (`μ = 0,01`)** | `0,12` | `88,83% ± 2,16%` | `93,50% ± 1,12%` | `96,22% ± 0,42%` | `95,16% ± 0,26%` | `0,80% ± 0,24%` | `0,1615 ± 0,0150` | `18,6 ± 2,3` |
| **SCAFFOLD không chệch** | `0,15`* | `95,50% ± 1,19%` | `97,22% ± 0,39%` | `97,39% ± 0,64%` | `96,86% ± 0,79%` | `0,71% ± 0,78%` | `0,1013 ± 0,0068` | `10,2 ± 1,9` |
| **FedNova không chệch** | `0,10` | `87,39% ± 4,38%` | `92,39% ± 3,15%` | `95,33% ± 0,77%` | `94,81% ± 0,71%` | `1,38% ± 0,78%` | `0,1697 ± 0,0181` | `23,6 ± 4,0` |
| **Tham chiếu tập trung** | `0,05` | `96,89% ± 0,30%` | `97,33% ± 0,42%` | `97,72% ± 0,36%` | `97,67% ± 0,21%` | `0,25% ± 0,08%` | `0,0877 ± 0,0078` | `3,2 ± 0,4` |

*\*`η_L = 0,15` của SCAFFOLD nằm tại biên trên lưới quét validation (đã nêu rõ trong phần giới hạn Chương 5.3).*

### Tóm tắt kiểm định thống kê ghép cặp (`paired t-test`, `n = 5, df = 4`)

- **SCAFFOLD − FedAvg:** `+1,70% ± 0,84%`, 95% CI `[+0,65; +2,74]`, `p = 0,011` (thắng `5/5` seeds); đạt `90%` nhanh hơn `8,4` vòng (`p = 0,002`).
- **SCAFFOLD − FedProx:** `+1,71% ± 0,84%`, `p = 0,011` (thắng `5/5` seeds).
- **SCAFFOLD − FedNova:** `+2,05% ± 0,63%`, `p = 0,002` (thắng `5/5` seeds).
- **FedProx − FedAvg:** `−0,01% ± 0,03%`, `p = 0,553` về accuracy; loss cuối cao hơn nhẹ trên `5/5` seeds (`+0,0005`, `p = 0,002`).
- **FedNova − FedAvg:** `−0,35% ± 0,56%`, 95% CI `[−1,05; +0,34]`, `p = 0,232` (chưa đủ cơ sở kết luận khác biệt hay tương đương; độ dao động nội run cao hơn do chuẩn hóa `1/τ_k`).
- **Centralized − SCAFFOLD:** `+0,81% ± 0,99%`, `p = 0,144` về accuracy (thắng `5/5` seeds); loss cuối thấp hơn (`−0,0137`, `p = 0,044`).

> Với `n = 5` hạt giống trên một tập chia `train/val/test` cố định, giá trị `p` hai phía nhỏ nhất của kiểm định phi tham số Wilcoxon là `0,0625`. Mọi suy luận thống kê được giới hạn trong phạm vi mô phỏng nhỏ này.

---

## 4. Hướng dẫn cài đặt và tái lập toàn bộ dự án

### Yêu cầu môi trường
- **Python:** `>= 3.10` (đã kiểm chứng trên `Python 3.14.3`, `Windows-11-10.0.26300-SP0` 64-bit)
- **Thư viện Python:** ghim trong `experiments/requirements.txt` (`numpy==2.4.3`, `scikit-learn==1.9.0`, `scipy==1.17.1`, `matplotlib==3.10.8`, `python-docx==1.2.0`, `Pillow==12.1.1`)
- **Xuất PDF từ DOCX (tùy chọn):** Microsoft Word trên Windows (dùng `scripts/export_word_pdf.ps1`)

### Cài đặt thư viện
```powershell
pip install -r experiments\requirements.txt
```

### Quy trình chạy tái lập từng bước
Từ thư mục gốc của dự án:

```powershell
# 1. Chạy thực nghiệm 5 hạt giống (~45 giây) và sinh config/results/partitions/csv/log
python experiments\fl_simulation.py

# 2. Sinh lại 5 hình vẽ 300-DPI và 13 ảnh phương trình PNG
python scripts\generate_figures.py

# 3. Sinh lại bảng kiểm chứng 31 tài liệu tham khảo (Reference_Verification.csv)
python scripts\generate_ref_csv.py

# 4. Dựng lại tệp báo cáo Federated_Learning_Final.docx từ dữ liệu mới nhất
python scripts\build_docx.py

# 5. (Windows + Microsoft Word) Cập nhật mục lục tự động và xuất Federated_Learning_Final.pdf
powershell -ExecutionPolicy Bypass -File scripts\export_word_pdf.ps1

# 6. Chạy kiểm thử QA tự động toàn diện
python scripts\verify_deliverables.py
```

---

## 5. Mô tả các tệp đầu ra & kiểm chứng QA

| Tệp | Nội dung chính |
|---|---|
| `experiments/config.json` | Phiên bản môi trường, seed, lưới quét validation từng thuật toán, ngân sách tính toán, sai số bất biến |
| `experiments/client_partitions.json` | Chỉ số mẫu đầy đủ của `train/val/test`, tập dev và 5 tập phân hoạch client |
| `experiments/results.json` | Chuỗi accuracy/loss 100 vòng, thống kê tổng hợp chưa làm tròn kép và `paired_tests` |
| `experiments/per_seed_summary.csv` | Chỉ số tổng kết từng seed kèm `LR_Used` |
| `experiments/per_round_metrics.csv` | Trung bình và Inter-Seed SD theo từng vòng `t = 1..100` |
| `experiments/experiment.log` | Nhật ký thực thi stdout của lần chạy kiểm chứng |
| `Reference_Verification.csv` | Audit chi tiết toàn bộ nguồn tài liệu (`31` tài liệu chính đánh số `[1]`–`[31]`, kèm lịch sử tinh gọn) |

Khi chạy `python scripts\verify_deliverables.py`, hệ thống tự động xác nhận:
1. Đủ `31/31` tài liệu tham khảo đánh số liên tục `[1]`–`[31]`, không thiếu/dangling trích dẫn.
2. Đủ `13/13` công thức, `5/5` hình vẽ, `6/6` bảng biểu được tham chiếu đầy đủ trong bài.
3. **Không** còn ký tự toán học thô (`_` hoặc `^`) trong phần thân và bảng của DOCX.
4. Có đầy đủ chú thích kho mã nguồn GitHub ở Chương 5 và chú thích hỗ trợ AI vẽ biểu đồ ở cuối Chương 9.
5. Toàn bộ số liệu trong Bảng 3 khớp chính xác tuyệt đối với `experiments/results.json`.
6. Không chứa các nhận định tuyệt đối hóa hoặc sai thống kê đã bị kiểm toán loại bỏ.

---

## 6. Minh bạch học thuật và tuyên bố sử dụng AI

- Toàn bộ quá trình xác định phạm vi nghiên cứu, hệ thống hóa cơ sở toán học, kiểm chứng tài liệu gốc, thiết lập và thực thi thực nghiệm mô phỏng, phân tích kết quả thống kê và chịu trách nhiệm nội dung đều do sinh viên thực hiện.
- Công cụ AI được sử dụng ở vai trò hỗ trợ phác thảo cấu trúc diễn đạt, rà soát chính tả/trình bày, hỗ trợ lập trình và hoàn thiện đồ họa cho các hình minh họa/biểu đồ kỹ thuật.

---

## 7. Trích dẫn kho lưu trữ

Nếu tham khảo mã nguồn hoặc cấu hình thực nghiệm trong thư mục này, vui lòng trích dẫn:

```text
Trần Đức Quang (2026). Học liên kết (Federated Learning): Nền tảng toán học, thách thức kỹ thuật và các ứng dụng hiện đại.
Báo cáo tiểu luận, Khoa Công nghệ Thông tin, Trường Đại học Công nghệ – ĐHQGHN.
Repository: https://github.com/quangtd2610/Federated-Learning-
```
