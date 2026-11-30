# Retail Shoplifting Detection

**Đồ án Big Data về phát hiện dấu hiệu trộm cắp trong video bán lẻ bằng Flow + HOG, Apache Spark và Multiple Instance Learning (MIL).**

Giảm từ **1.160 xuống 128 chiều** giúp embedding Parquet nhỏ hơn khoảng **8,8 lần**. Trên cùng tập test v2, AP trung bình giảm từ **0,7444 xuống 0,7211**, còn tỷ lệ báo nhầm trung bình giữ ở **24,19%**.

[Kết quả thực nghiệm](#kết-quả-thực-nghiệm-v2) · [Chạy demo](#chạy-demo-streamlit) · [Tái lập trên Kaggle](#tái-lập-thực-nghiệm-trên-kaggle)

## Dữ liệu và pipeline

Bộ dữ liệu gồm **976 video** từ MNNIT và Zenodo, với hai nhãn cấp video là **Normal** và **Shoplifting**. Pipeline trích được **4.479 đoạn theo dõi người từ 917 video**. Mỗi đoạn có **1.160 đặc trưng** gồm thống kê Optical Flow và HOG.

| Bước | Notebook v2 | Xử lý và đầu ra |
| --- | --- | --- |
| 01 · Chia dữ liệu | [Kiểm tra và chia tập](notebooks/01-data-audit-split-v2.ipynb) | Gom video trùng và các clip Zenodo chung tiền tố trước hậu tố `_TrimN` vào cùng nhóm. Chia 454 nhóm thành **687 train, 147 validation và 142 test** theo số video. Xuất `split_manifest.csv` và `split_summary.csv`. |
| 02 · Trích xuất | [Optical Flow và HOG](notebooks/02-optical-flow-features-v2.ipynb) | Lấy mẫu khoảng 5 FPS, dùng YOLOv8n và ByteTrack để theo dõi người. Tính đặc trưng trên cửa sổ 2 giây, bước trượt 1 giây. Xuất `segment_features.parquet`, `feature_config.json` và `expected_videos.csv`. |
| 03 · Giảm chiều | [PCA và đối chứng trên Spark](notebooks/03-spark-pca-three-methods-v2.ipynb) | Spark đọc Parquet trực tiếp. Fit bộ chuẩn hóa và phép chiếu trên train, đo phương sai giữ lại trên validation. Xuất `embeddings/`, `reduction_manifest.json`, `projection_parameters.npz` và `reduction_quality.csv`. |
| 04 · Đánh giá | [MIL v2 · bản chính](notebooks/04-train-evaluate-mil-v2.ipynb) | Huấn luyện từ nhãn cấp video, gộp điểm các đoạn bằng max hoặc trung bình top‑3. So sánh các biểu diễn, đối chứng Flow-only/HOG-only và baseline chỉ dùng metadata. Xuất bảng đánh giá, biểu đồ và bundle PCA 128 cho demo. |

Mỗi nhóm video gốc chỉ thuộc một tập. Ngưỡng cảnh báo được chọn trên validation với mục tiêu **FPR tối đa 20% trên các video Normal có điểm**. Sau đó notebook áp dụng ngưỡng đã chọn lên test.

## Kết quả thực nghiệm v2

Ba cấu hình dưới đây được đánh giá trên cùng tập test với seed **42, 73 và 101**. AP trình bày theo trung bình ± độ lệch chuẩn mẫu. FPR và recall là trung bình qua ba seed.

| Cấu hình | Phương sai giữ lại trên validation | Parquet | AP test | FPR test | Recall test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw Flow + HOG · 1.160 chiều | 100% | 19,91 MiB | **0,7444 ± 0,0126** | 24,19% | 58,11% |
| Spark PCA · 128 chiều | 79,25% | **2,26 MiB** | 0,7211 ± 0,0105 | 24,19% | 55,86% |
| Spark PCA · 210 chiều | **85,02%** | 3,66 MiB | 0,7127 ± 0,0100 | 30,65% | **66,22%** |

- **PCA 128** giảm **88,97% số chiều** với mức giảm AP **0,0233** so với Raw.
- **PCA 210** là cấu hình nhỏ nhất trong khảo sát đạt mốc giữ **85% phương sai**. Cấu hình này có recall cao nhất và FPR cao nhất trong ba đối chứng.
- **Độ phủ test đạt 95,77%**. Các chỉ số trên tính trên **136/142 video có điểm**, gồm **62/67 Normal** và **74/75 Shoplifting**. Sáu video thiếu đặc trưng vẫn có dòng trong `test_predictions.csv` với trạng thái `no_features`.

**AP** đo chất lượng xếp hạng video theo điểm. **FPR** là tỷ lệ video Normal bị báo nhầm. **Recall** là tỷ lệ video Shoplifting được phát hiện ở ngưỡng đã chọn.

Benchmark Spark `local[2]` đo riêng bước fit PCA, lần lượt **2,34 giây** với 3.210 dòng train, **4,20 giây** với 12.840 dòng và **13,45 giây** với 51.360 dòng. Hai mức lớn hơn được tạo bằng cách nhân bản các dòng train để đo thời gian xử lý.

## Chạy demo Streamlit

Bundle xuất từ **NB04 v2** dùng **Spark PCA 128**, pooling trung bình top‑3, **seed 73** và ngưỡng cấp video **0,6436**. Trên 136 video test có điểm, riêng bundle này đạt **AP 0,7157**, **ROC-AUC 0,7173**, **FPR 24,19%** và **recall 51,35%**.

Đặt bốn file từ cùng một lượt xuất vào thư mục sau.

```text
artifacts/retail_mil_models_v2/
├── feature_config.json
├── mil.pt
├── model_config.json
└── preprocess.joblib
```

Từ thư mục gốc của repo, dùng Python **3.10 hoặc 3.11** và đặt file `yolov8n.pt` đã dùng ở NB02 v2 tại thư mục gốc. Demo kiểm tra SHA-256 của trọng số theo cấu hình đã lưu.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r demo/requirements.txt

RETAIL_MODEL_DIR=artifacts/retail_mil_models_v2 \
RETAIL_YOLO_WEIGHTS=yolov8n.pt \
python -m streamlit run demo/app.py
```

Mở [http://127.0.0.1:8501](http://127.0.0.1:8501) và chọn chế độ phân tích.

- **Tải video MP4 tối đa 100 MB.** Xem điểm theo thời gian, phát lại và tải video có khung đánh dấu. Nếu đổi **Ngưỡng tô khung theo điểm đoạn**, bấm **Áp dụng ngưỡng** để dựng lại video.
- **Camera trực tiếp.** Dùng camera của máy chạy Streamlit. Cấp quyền camera nếu hệ điều hành yêu cầu và bấm **Dừng camera** khi xem xong.

Ngưỡng tô khung điều khiển phần hiển thị theo đoạn. Cảnh báo cấp video dùng ngưỡng trong bundle. Khung đánh dấu giúp người xem định vị đoạn cần rà soát.

### Đối chiếu đầu ra notebook và demo

Dùng manifest, bundle và `test_predictions.csv` từ cùng lượt chạy. Có thể lặp lại cờ `--video-id` để chỉ kiểm tra các clip cần đối chiếu.

```bash
python -m scripts.check_demo_parity \
  --bundle artifacts/retail_mil_models_v2 \
  --manifest /path/to/split_manifest.csv \
  --data-root data \
  --output outputs/demo-parity-v2.csv
```

Script đối chiếu độ phủ, điểm và quyết định ở ngưỡng đã lưu. Mã thoát là `1` nếu phát hiện sai khác ngoài dung sai. Khi kiểm tra khác biệt giữa hai môi trường, xem trường `package_versions` trong `feature_config.json` và [các phiên bản thư viện đã kiểm tra](demo/requirements-repro.txt).

## Tái lập thực nghiệm trên Kaggle

Chạy **NB01 → NB02 → NB03 → NB04** và gắn đầu ra từng bước vào bước kế tiếp. Khi dùng các phiên Kaggle riêng, trỏ biến môi trường tới đường dẫn mount thực tế dưới `/kaggle/input`.

| Bước | Đầu vào cần cấu hình | Đầu ra mặc định dưới `/kaggle/working` |
| --- | --- | --- |
| NB01 | `RETAIL_DATA_ROOT` trỏ tới thư mục video. Có thể dùng `REVIEWED_PAIRS` để bổ sung nhóm video đã xác minh. | `retail_split_v2/` |
| NB02 | `RETAIL_SPLIT_MANIFEST` trỏ tới `split_manifest.csv`. Đặt thêm `RETAIL_DATA_ROOT` nếu vị trí mount video thay đổi. Giữ `MAX_VIDEOS=None` để xử lý toàn bộ. | `retail_flow_v2/` |
| NB03 | `RETAIL_FEATURE_DIR` trỏ tới thư mục chứa `segment_features.parquet`. Đặt `RETAIL_BENCHMARK=1` để xuất `spark_scaling.csv`. | `retail_reduction_v2/` |
| NB04 | `RETAIL_REDUCTION_DIR` trỏ tới thư mục đầu ra NB03 có manifest, tham số chiếu và `embeddings/`. `RETAIL_MODEL_DIR` cho phép đổi thư mục lưu kết quả. | `retail_mil_models_v2/` |

### Tệp kết quả để kiểm tra và vẽ lại

| Tệp | Nội dung |
| --- | --- |
| `missing_feature_videos.csv`, `extraction_errors.csv` | Video thiếu đặc trưng và lỗi trích xuất từ NB02 |
| `reduction_quality.csv`, `spark_scaling.csv` | Phương sai giữ lại, dung lượng embedding và benchmark Spark từ NB03 |
| `validation_seed_summary.csv`, `test_summary.csv` | Kết quả validation qua các seed và kết quả test theo cấu hình, seed và nguồn |
| `test_predictions.csv`, `test_metrics.json` | Điểm từng video và chỉ số test của bundle đã xuất |

Để chỉ vẽ lại kết quả, đặt bốn tệp NB04 trong hai dòng cuối của bảng vào cùng một thư mục. Đặt `RETAIL_MODEL_DIR` tới thư mục đó, ưu tiên đường dẫn tuyệt đối nếu mở Jupyter từ `notebooks/`. Chạy cell cuối trong **NB04 v2** để tạo `figures/v2_model_comparison.png` và `figures/v2_exported_bundle.png`.

## Thực nghiệm ban đầu v1

V1 khảo sát Spark PCA, randomized SVD trên driver và PCA ngẫu nhiên trên ma trận Gram. Spark PCA cần **218 chiều** để giữ ít nhất 85% phương sai trên validation. PCA 128 đạt AP validation **0,8387** và được chọn để test với một seed, dùng ngưỡng tối ưu F1 trên validation.

Trên **132/147 video test có đặc trưng**, PCA 128 đạt **AP 0,7758**, **ROC-AUC 0,7202**, **F1 0,7374** và **recall 86,84%**. Có **37/56 video Normal** bị báo nhầm. Khi rà soát dữ liệu, nhóm phát hiện các clip Zenodo từ cùng video gốc xuất hiện ở cả train và test. V2 chia lại theo nhóm video gốc và đổi quy tắc chọn ngưỡng, nên phép so sánh giảm chiều chính sử dụng các đối chứng trên cùng tập test v2.

[NB01 v1](notebooks/01-data-audit-split.ipynb) · [NB02 v1](notebooks/02-optical-flow-features.ipynb) · [NB03 v1](notebooks/03-spark-pca-three-methods-testk.ipynb) · [NB04 v1](notebooks/04-train-evaluate-mil-3method-testk.ipynb)
