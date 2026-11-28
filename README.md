# Retail Shoplifting Detection

Đồ án Big Data khảo sát ảnh hưởng của việc giảm chiều đặc trưng Flow + HOG đến khả năng phát hiện hành vi trộm cắp trong video bán lẻ. Câu hỏi thực nghiệm là giảm được bao nhiêu dung lượng lưu trữ và hiệu năng phát hiện thay đổi thế nào khi giảm số chiều.

Pipeline dùng YOLOv8n và ByteTrack để theo dõi người, Apache Spark để chuẩn hóa và chiếu đặc trưng, và Multiple Instance Learning (MIL) để chấm điểm từ nhãn cấp video. Trên 976 video từ MNNIT và Zenodo, cả hai phiên bản trích được **4.479 đoạn-người từ 917 video**, mỗi đoạn có **1.160 đặc trưng**.

## Thực nghiệm v1

V1 là lần khảo sát ban đầu để xác định mức giảm chiều phù hợp và chọn một cấu hình MIL để đánh giá test.

| Giai đoạn | Notebook | Nội dung và đầu ra |
| --- | --- | --- |
| 01 · Kiểm tra và chia dữ liệu | [NB01 v1](notebooks/01-data-audit-split.ipynb) | Kiểm tra metadata và khả năng giải mã, gom các bản trùng phát hiện bằng SHA-256 và fingerprint, rồi chia 683 train, 146 validation và 147 test. Xuất `split_manifest.csv`. |
| 02 · Trích xuất đặc trưng | [NB02 v1](notebooks/02-optical-flow-features.ipynb) | Lấy mẫu khoảng 5 FPS, theo dõi người và tính Flow + HOG theo cửa sổ 2 giây, bước trượt 1 giây. Xuất `flow_hog_features.npz`, `feature_config.json` và `expected_videos.csv`. |
| 03 · Giảm chiều | [NB03 v1](notebooks/03-spark-pca-three-methods-testk.ipynb) | Nạp đặc trưng vào driver rồi đưa sang Spark. Fit bộ chuẩn hóa và cơ sở chiếu trên train. So sánh Spark PCA, randomized SVD trực tiếp trên driver và PCA ngẫu nhiên trên ma trận Gram. Xuất embedding Parquet và `reduction_quality.csv`. |
| 04 · Huấn luyện và đánh giá | [NB04 v1](notebooks/04-train-evaluate-mil-3method-testk.ipynb) | Chạy một seed, chọn cấu hình theo AP validation và ngưỡng theo F1 validation. Chỉ đưa cấu hình đã chọn ra test. |

Spark PCA cần **218 chiều** để giữ ít nhất 85% phương sai trên validation. PCA 128 đạt AP validation **0,8387** và được chọn để đánh giá test. Trên **132/147 video có đặc trưng**, cấu hình này đạt AP **0,7758**, ROC-AUC **0,7202**, F1 **0,7374** và recall **86,84%**. Có **37/56 video Normal** bị báo nhầm ở ngưỡng đã chọn.

Sau khi đối chiếu tên file, các clip Zenodo có chung tiền tố video gốc vẫn xuất hiện ở cả train và test. Đây là lý do v2 chia lại dữ liệu theo nhóm video gốc và chạy lại các phép so sánh.

## Thực nghiệm v2

V2 là kết quả chính của đồ án. Các clip Zenodo có chung tiền tố trước hậu tố `_TrimN` được gom cùng nhóm, bên cạnh các bản trùng đã phát hiện. Mỗi nhóm chỉ thuộc một tập. Ba cấu hình chính được đánh giá trên cùng test qua ba seed (42, 73, 101).

| Giai đoạn | Notebook | Nội dung và đầu ra |
| --- | --- | --- |
| 01 · Chia theo video gốc | [NB01 v2](notebooks/01-data-audit-split-v2.ipynb) | Tạo 454 nhóm và chia 687 train, 147 validation, 142 test. Xuất `split_manifest.csv` và `split_summary.csv`. |
| 02 · Trích xuất và kiểm tra độ phủ | [NB02 v2](notebooks/02-optical-flow-features-v2.ipynb) | Dùng thiết lập Flow + HOG của v1 với manifest mới. Xuất thêm `segment_features.parquet`, ghi trạng thái video thiếu đặc trưng và lưu SHA-256 của trọng số YOLO. |
| 03 · Giảm chiều và đo hiệu năng Spark | [NB03 v2](notebooks/03-spark-pca-three-methods-v2.ipynb) | Spark đọc Parquet trực tiếp. Fit bộ chuẩn hóa và cơ sở chiếu trên train, chọn mốc phương sai trên validation. Xuất embedding, `reduction_manifest.json`, `reduction_quality.csv` và `spark_scaling.csv` khi bật benchmark. |
| 04 · Đối chứng, đánh giá và đóng gói | [NB04 v2](notebooks/04-train-evaluate-mil-v2.ipynb) | So sánh các biểu diễn, Flow-only/HOG-only, cách gộp điểm và baseline metadata. Chọn ngưỡng theo mục tiêu FPR tối đa 20% trên các video Normal có điểm ở validation. Báo độ phủ theo nguồn và xuất bundle demo. |

### Kết quả chính v2

| Cấu hình | Phương sai giữ lại trên validation | Parquet | AP test (trung bình ± độ lệch chuẩn) | FPR test | Recall test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw Flow + HOG · 1.160 chiều | 100% | 19,91 MiB | **0,7444 ± 0,0126** | 24,19% | 58,11% |
| Spark PCA · 128 chiều | 79,25% | **2,26 MiB** | 0,7211 ± 0,0105 | 24,19% | 55,86% |
| Spark PCA · 210 chiều | **85,02%** | 3,66 MiB | 0,7127 ± 0,0100 | 30,65% | **66,22%** |

AP (Average Precision) đo khả năng xếp hạng video. FPR là tỷ lệ video Normal bị báo nhầm ở ngưỡng đã chọn. Chỉ số test tính trên **136/142 video có đặc trưng (95,77%)**, gồm 62/67 video Normal và 74/75 video Shoplifting. FPR và recall trong bảng là trung bình ba seed.

PCA 128 giảm **88,97% số chiều** và cho file Parquet nhỏ hơn khoảng **8,8 lần**, với AP test giảm **0,0233** so với Raw trên cùng tập test v2. PCA 210 là mức nhỏ nhất đạt mục tiêu giữ 85% phương sai. Ở ngưỡng đã chọn, cấu hình này có recall cao hơn và FPR cũng cao hơn. V1 và v2 dùng tập test và quy tắc chọn ngưỡng khác nhau, do đó phép so sánh chính của đồ án là **Raw và PCA 128 trong v2**.

Benchmark v2 chạy trên Spark `local[2]`. Thời gian riêng của bước fit PCA là **2,34 giây** với 3.210 dòng train, **4,20 giây** với 12.840 dòng và **13,45 giây** với 51.360 dòng. Hai mức lớn hơn được tạo bằng cách nhân bản hàng để đo chi phí xử lý.

## Chạy lại thực nghiệm trên Kaggle

Chạy tuần tự **NB01 → NB02 → NB03 → NB04** trong cùng phiên bản. Gắn output bước trước vào bước sau. Khi chạy ở các phiên riêng, dùng đường dẫn thực tế dưới `/kaggle/input`. Đặt biến môi trường trong một cell trước cell đọc cấu hình, ví dụ `os.environ['RETAIL_FEATURE_DIR'] = '/kaggle/input/.../retail_flow_v2'`.

| Bước | Thiết lập v1 | Thiết lập v2 | Thư mục output mặc định dưới `/kaggle/working` (v1 / v2) |
| --- | --- | --- | --- |
| 01 | Sửa `DATA_ROOT` trong notebook. | Đặt `RETAIL_DATA_ROOT` tới thư mục video. Có thể bổ sung nhóm đã xác minh bằng `REVIEWED_PAIRS`. | `retail_flow` / `retail_split_v2` |
| 02 | Sửa `MANIFEST` tới CSV của NB01 v1. | Đặt `RETAIL_SPLIT_MANIFEST` tới CSV của NB01 v2. Nếu thay vị trí mount video, đặt thêm `RETAIL_DATA_ROOT`. | `retail_flow` / `retail_flow_v2` |
| 03 | `RETAIL_FEATURE_DIR` trỏ tới thư mục chứa `flow_hog_features.npz`. | `RETAIL_FEATURE_DIR` trỏ tới thư mục chứa `segment_features.parquet`. Đặt `RETAIL_BENCHMARK=1` để đo hiệu năng. | `retail_reduction_testk_218` / `retail_reduction_v2` |
| 04 | `RETAIL_REDUCTION_DIR` trỏ tới thư mục chứa `reduction_manifest.json` của v1. | `RETAIL_REDUCTION_DIR` trỏ tới thư mục chứa `reduction_manifest.json` của v2. | `retail_mil_models` / `retail_mil_models_v2` |

Giữ `MAX_VIDEOS=None` ở NB02 khi chạy toàn bộ dữ liệu. Dùng `missing_feature_videos.csv` và `extraction_errors.csv` để kiểm tra các video thiếu đặc trưng. Để lấy số liệu v2 cho báo cáo, dùng `reduction_quality.csv` và `spark_scaling.csv` từ NB03, cùng `validation_seed_summary.csv` và `test_summary.csv` từ NB04. Trong `test_predictions.csv`, video thiếu đặc trưng được ghi trạng thái `no_features`.

## Chạy demo Streamlit

Dùng bundle từ **NB04 v2**. Bundle đã xuất chọn **Raw Flow + HOG, 1.160 chiều, seed 101**, với ngưỡng điểm cấp video **0,7386**. Đây là một lần huấn luyện cụ thể. Xem `test_metrics.json` cho chỉ số của bundle và `test_summary.csv` cho kết quả qua ba seed.

Lấy bốn file cùng lượt chạy từ `/kaggle/working/retail_mil_models_v2/` và đặt vào:

```text
artifacts/retail_mil_models_v2/
├── feature_config.json
├── mil.pt
├── model_config.json
└── preprocess.joblib
```

Từ thư mục gốc, dùng Python 3.10 hoặc 3.11 và đúng trọng số YOLO đã dùng trong NB02 v2. Demo kiểm tra SHA-256 theo cấu hình đã lưu.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r demo/requirements.txt

RETAIL_MODEL_DIR=artifacts/retail_mil_models_v2 \
RETAIL_YOLO_WEIGHTS=yolov8n.pt \
python -m streamlit run demo/app.py
```

Mở <http://127.0.0.1:8501>. Có hai chế độ:

- **Tải video MP4 (tối đa 100 MB).** Xem điểm theo thời gian và bản phát lại có khung đánh dấu. Sau khi chỉnh **Ngưỡng tô khung theo điểm đoạn**, bấm **Áp dụng ngưỡng** để dựng lại bản phát.
- **Camera trực tiếp.** Dùng camera của máy chạy Streamlit. Cấp quyền camera nếu hệ điều hành yêu cầu và bấm **Dừng camera** khi xem xong.

Ngưỡng tô khung áp dụng cho điểm đoạn. Quyết định cấp video dùng ngưỡng lưu trong bundle. Các khung đánh dấu dùng để hỗ trợ người xem rà soát.

### Đối chiếu điểm giữa notebook và demo

Dùng manifest và bundle cùng lượt chạy. Có thể thêm nhiều cờ `--video-id` để chọn các clip cần đối chiếu. Xem [danh sách phiên bản demo đã kiểm tra](demo/requirements-repro.txt) và trường `package_versions` trong cấu hình đặc trưng khi điểm khác nhau giữa hai môi trường.

```bash
python -m scripts.check_demo_parity \
  --bundle artifacts/retail_mil_models_v2 \
  --manifest /path/to/split_manifest.csv \
  --data-root data \
  --output outputs/demo-parity-v2.csv
```

Script đối chiếu độ phủ, điểm và quyết định ở ngưỡng đã lưu. Mã thoát là 1 nếu có sai khác ngoài dung sai.
