# Retail Shoplifting Detection

Đồ án Big Data khảo sát mức giảm chiều của đặc trưng Flow + HOG trong video cửa hàng và ảnh hưởng của việc giảm chiều đến khả năng phát hiện shoplifting. Pipeline dùng YOLOv8n và ByteTrack để theo dõi người, Apache Spark để chuẩn hóa và chiếu đặc trưng, và Multiple Instance Learning (MIL) để chấm điểm video từ nhãn cấp video.

## Kết quả chính

Trên dữ liệu MNNIT và Zenodo, NB02 trích xuất **4.479 đoạn-người từ 917/976 video**. Mỗi đoạn có **1.160 đặc trưng**.

| Biểu diễn | Giảm số chiều | Phương sai giữ lại trên validation | Parquet | AP validation của MIL |
| --- | ---: | ---: | ---: | ---: |
| Baseline chuẩn hóa · 1.160 chiều | 0,00% | 100,00% | 19,91 MiB | 0,7973 |
| Spark PCA · 128 chiều | 88,97% | 78,79% | 2,27 MiB | **0,8387** |
| Spark PCA · 218 chiều | 81,21% | **85,03%** | 3,81 MiB | 0,8307 |
| Spark PCA · 232 chiều | 80,00% | 85,79% | 4,05 MiB | 0,8106 |

**218 chiều** là mức nhỏ nhất trong cơ sở Spark PCA đã fit đạt mục tiêu giữ ít nhất 85% phương sai trên validation. **128 chiều** cho AP validation cao nhất trong 25 cấu hình MIL của lượt chạy đã lưu và được chọn để đánh giá test.

Trên test, MIL với Spark PCA 128 đạt **AP 0,7758**, **ROC-AUC 0,7202** và **F1 0,7374** trên **132/147 video (89,80%)** có đặc trưng. Tại ngưỡng phân loại chọn từ validation, mô hình cảnh báo đúng 66/76 video Shoplifting và cảnh báo sai 37/56 video Normal có điểm. Trong 15 video test thiếu đặc trưng có 13 Normal và 2 Shoplifting.

## Chạy thực nghiệm trên Kaggle

| Bước | Notebook | Đầu vào và đầu ra |
| --- | --- | --- |
| 01 | [Kiểm tra dữ liệu và chia tập](notebooks/01-data-audit-split.ipynb) | Đặt `DATA_ROOT` tới thư mục chứa video theo nguồn và nhãn. Kiểm tra metadata, gom các video trùng đã phát hiện rồi xuất `split_manifest.csv`. |
| 02 | [Trích xuất Flow + HOG](notebooks/02-optical-flow-features.ipynb) | Gắn dữ liệu video và manifest từ NB01. Sửa `MANIFEST` theo phiên chạy, kiểm tra các đường dẫn MP4 và dùng `MAX_VIDEOS=None` để xử lý toàn bộ. |
| 03 | [So sánh giảm chiều và chọn k](notebooks/03-spark-pca-three-methods-testk.ipynb) | Gắn `flow_hog_features.npz`, `feature_config.json` và `expected_videos.csv` từ NB02. Chạy CPU và xuất Parquet, tham số chiếu cùng bảng chất lượng. |
| 04 | [Huấn luyện và đánh giá MIL](notebooks/04-train-evaluate-mil-3method-testk.ipynb) | Gắn toàn bộ output NB03. Notebook huấn luyện theo manifest, chọn mô hình trên validation và xuất kết quả test cùng bộ mô hình cho demo. |

NB01 chia train, validation và test theo nhóm nội dung đã phát hiện. NB02 lấy mẫu khoảng 5 FPS và tạo vector Flow + HOG trên cửa sổ 2 giây của từng track. Video không tạo được cửa sổ hợp lệ xuất hiện trong `missing_feature_videos.csv`. Dùng `extraction_errors.csv` để đối chiếu các lỗi xử lý đã ghi.

NB03 fit bộ chuẩn hóa và ba cơ sở chiếu chỉ trên train. Ba nhánh gồm Spark PCA (`pca`), randomized SVD trực tiếp trên driver (`rsvd`) và PCA ngẫu nhiên trên ma trận Gram (`rsvd_gram`). Notebook fit đến 232 chiều, tính phương sai tích lũy của Spark PCA trên validation và tự thêm mức nhỏ nhất đạt 85% vào danh sách xuất của cả ba nhánh. Lượt đã lưu xuất 25 biểu diễn, gồm một baseline và tám mức chiều cho mỗi nhánh. Xem phương sai, sai số tái tạo và dung lượng trong `reduction_quality.csv`. Các số đo Spark đã lưu dùng cấu hình cục bộ `local[2]`.

NB03 mặc định ghi vào `/kaggle/working/retail_reduction_testk_218`. Nếu có nhiều bộ input, đặt `RETAIL_FEATURE_DIR` ở NB03 hoặc `RETAIL_REDUCTION_DIR` ở NB04 trước cell đọc dữ liệu. Khi chạy NB04 trong phiên Kaggle riêng, dùng đường dẫn input thực tế chứa `reduction_manifest.json`.

NB04 gộp tối đa ba logit đoạn-người cao nhất để chấm điểm video. Notebook chọn cấu hình theo Average Precision (AP) và chọn ngưỡng phân loại theo F1 trên validation. Test dùng cấu hình và ngưỡng đã chốt. Xem `validation_comparison.csv`, `test_metrics.json` và `test_predictions.csv` trong `/kaggle/working/retail_mil_models`.

## Chạy demo Streamlit

Tải bốn file từ cùng một lượt NB04 và đặt vào thư mục sau:

```text
artifacts/retail_mil_models/
├── feature_config.json
├── mil.pt
├── model_config.json
└── preprocess.joblib
```

Dùng bộ mô hình do bạn tạo hoặc từ nguồn tin cậy vì demo nạp `preprocess.joblib`. Có thể đặt `RETAIL_MODEL_DIR` để dùng thư mục khác. Nếu đã có `yolov8n.pt`, đặt file ở thư mục gốc dự án hoặc dùng `RETAIL_YOLO_WEIGHTS` để trỏ tới trọng số. Ultralytics có thể tải trọng số ở lần phân tích đầu tiên.

Từ thư mục gốc, dùng Python 3.10 hoặc 3.11:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r demo/requirements.txt
python -m streamlit run demo/app.py
```

Mở <http://127.0.0.1:8501>.

- **Tải video.** Chọn MP4 dung lượng tối đa 100 MB. Demo tự phân tích, dựng bản phát lại có khung và hiển thị điểm theo thời gian. Sau khi chỉnh thanh **Ngưỡng tô khung theo điểm đoạn** trong sidebar, bấm **Áp dụng ngưỡng** để dựng lại khung từ điểm đã tính. Trong lúc chọn ngưỡng, bản phát lại hiện tại vẫn dùng ngưỡng đã áp dụng trước đó.
- **Camera trực tiếp.** Bấm **Mở camera** để dùng camera của máy chạy Streamlit. Thanh ngưỡng trong sidebar điều khiển cảnh báo theo đoạn. Trên macOS, cấp quyền Camera cho ứng dụng chạy Streamlit nếu hệ thống yêu cầu. Bấm **Dừng camera** khi xem xong.

Thanh ngưỡng dùng cho điểm đoạn. Kết quả phân loại toàn video dùng ngưỡng đã lưu từ validation. Điểm và khung đánh dấu các đoạn cần người xem rà soát. Demo chạy với bộ mô hình NB04 và trọng số YOLO. Spark và Java dùng ở bước NB03.

## Thực nghiệm v2 theo video gốc

Kết quả ở đầu README thuộc lần chạy ban đầu. Dùng các thư mục v2 riêng để so sánh trên phép chia theo nhóm.

| Bước | Notebook | Thiết lập và đầu ra |
| --- | --- | --- |
| 01 | [Chia theo video gốc](notebooks/01-data-audit-split-v2.ipynb) | Đặt `RETAIL_DATA_ROOT` trỏ tới dữ liệu. Kiểm tra các nhóm Zenodo theo tiền tố `main…_TrimN` và nhập thêm `REVIEWED_PAIRS` nếu xác minh được các clip từ cùng phiên quay. Output mặc định `retail_split_v2/split_manifest.csv` trong `/kaggle/working`. |
| 02 | [Trích Flow + HOG](notebooks/02-optical-flow-features.ipynb) | Đặt `RETAIL_SPLIT_MANIFEST` tới manifest v2 đã mount, `RETAIL_FEATURE_DIR=/kaggle/working/retail_flow_v2` và `MAX_VIDEOS=None`. Đặt `RETAIL_DATA_ROOT` nếu vị trí mount video đã đổi. Lưu lại file trọng số YOLO đã sử dụng. |
| 03 | [Giảm chiều bằng Spark](notebooks/03-spark-pca-three-methods-v2.ipynb) | Gắn output NB02 và đặt `RETAIL_FEATURE_DIR` tới thư mục chứa `segment_features.parquet`. Output mặc định `/kaggle/working/retail_reduction_v2`. Tùy chọn `RETAIL_BENCHMARK=1` ghi `spark_scaling.csv`. |
| 04 | [Đối chứng và đánh giá MIL](notebooks/04-train-evaluate-mil-v2.ipynb) | Gắn output NB03. `RETAIL_REDUCTION_DIR` trỏ tới input và `RETAIL_MODEL_DIR` trỏ tới output, mặc định `/kaggle/working/retail_mil_models_v2`. Đặt `RETAIL_MAX_FPR` trước khi chạy, mặc định 0,20 trên các video Normal có điểm ở validation. |

Trên Kaggle, đặt biến môi trường bằng `os.environ['TÊN_BIẾN'] = 'giá trị'` trong một cell trước cell đọc thiết lập. Khi chạy ở phiên Kaggle khác, dùng đường dẫn thực tế trong `/kaggle/input` của output đã gắn. Lưu `split_manifest.csv` cùng kết quả để đối chiếu các clip.

Đọc `validation_seed_summary.csv` để so sánh các đối chứng qua ba seed. Đọc `test_summary.csv` để xem độ phủ, AP và tỷ lệ báo giả theo nguồn. Các video thiếu đặc trưng có trạng thái `no_features` trong `test_predictions.csv`. AP, ROC-AUC và FPR tính trên các video có điểm. Cột `misses_or_unscored` cộng cả video Shoplifting thiếu điểm. Ngưỡng chọn ở validation có thể cho FPR khác trên test.

Benchmark nhân bản hàng đặc trưng để đo hiệu năng Spark. Dùng `RETAIL_SPARK_MASTER` để so sánh các cấu hình, ví dụ `local[2]` và `local[4]`. Đặt thư mục output khác cho mỗi lần chạy và dùng Spark UI để xem tài nguyên của executor khi chạy trên cluster.

### Kiểm tra demo với bundle v2

Đặt `RETAIL_MODEL_DIR` tới bundle NB04 v2 và `RETAIL_YOLO_WEIGHTS` tới file trọng số NB02. Demo so SHA-256 với cấu hình đã lưu. [Danh sách phiên bản demo đã kiểm tra trên máy local](demo/requirements-repro.txt) là mốc tái lập cho môi trường Python 3.10 của máy này. Khi đối chiếu với Kaggle, xem thêm `package_versions` trong `feature_config.json`.

Từ thư mục gốc, dùng manifest và bundle cùng lần chạy. Có thể thêm nhiều cờ `--video-id` để chọn clip cụ thể.

```bash
python -m scripts.check_demo_parity \
  --bundle artifacts/retail_mil_models_v2 \
  --manifest /path/to/split_manifest.csv \
  --data-root data \
  --output outputs/demo-parity-v2.csv
```

Script đối chiếu độ phủ, điểm và quyết định ở ngưỡng đã lưu, rồi trả mã thoát 1 khi có sai khác ngoài dung sai. Việc kiểm định cảnh báo trực tiếp cần một tập CCTV dài, nhãn thời gian và quy tắc gộp các cảnh báo liên tiếp trước khi tính số báo giả mỗi giờ.
