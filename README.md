# Retail Shoplifting Detection

## Demo Streamlit

Demo chạy cục bộ trên máy và dùng bộ mô hình đã xuất từ NB04. Tải thư mục
`/kaggle/working/retail_mil_models` từ Kaggle rồi đặt bốn file cùng lượt huấn luyện
vào `artifacts/retail_mil_models/`:

- `mil.pt`
- `preprocess.joblib`
- `feature_config.json`
- `model_config.json`

Dùng bộ artifact NB04 do bạn tạo hoặc từ nguồn tin cậy vì demo nạp
`preprocess.joblib`. Nếu đã có trọng số `yolov8n.pt`, đặt tại thư mục gốc
hoặc đặt `RETAIL_YOLO_WEIGHTS` trỏ tới file. Ultralytics có thể tải trọng số
YOLO ở lần phân tích đầu tiên. Biến `RETAIL_MODEL_DIR` có thể trỏ tới bộ
mô hình ở đường dẫn khác.

Dùng Python 3.10 hoặc 3.11. Từ thư mục repo, chạy:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r demo/requirements.txt
python -m streamlit run demo/app.py
```

Mở `http://127.0.0.1:8501`. Chọn **Tải video**, tải MP4 để demo tự phân tích và hiển thị bản phát lại có khung cùng bảng điểm CSV. Sau khi đổi ngưỡng tô khung,
bấm **Áp dụng ngưỡng cho video** ở thanh bên để cập nhật bản phát lại.
Chọn **Camera trực tiếp** và bấm **Mở camera** để xem điểm cập nhật từ
camera của máy chạy demo. Trên macOS, cấp quyền Camera cho ứng dụng chạy
Streamlit (ví dụ Terminal) nếu hệ thống yêu cầu. Bấm **Dừng camera** khi xem xong.
Ngưỡng tô khung chỉ điều khiển phần hiển thị. Quyết định ở cấp video
dùng ngưỡng đã lưu từ validation NB04.

Demo dùng YOLOv8n, ByteTrack, Flow + HOG 1.160 chiều, phép chiếu từ NB04
và MIL top-k. Spark và Java chỉ cần cho NB03. Khung và điểm từng đoạn
giúp rà soát, do mô hình được huấn luyện với nhãn cấp video.

## Hoàn thiện thực nghiệm giảm chiều

### 1. Đo độ phủ và cảnh báo sai theo nguồn

Sau khi chạy NB01–NB04, tải `split_manifest.csv` của NB01 và
`test_predictions.csv` của NB04 từ cùng lượt chạy. Chạy đoạn sau trong một
cell notebook, đổi hai đường dẫn nếu cần.

```python
import pandas as pd

manifest = pd.read_csv("split_manifest.csv", usecols=["video_id", "source", "split", "label"])
pred = pd.read_csv("test_predictions.csv", usecols=["video_id", "label", "score", "predicted"])
expected = manifest.loc[manifest.split.eq("test")]
assert pred.video_id.isin(expected.video_id).all()
audit = expected.merge(pred, on=["video_id", "label"], how="left", validate="one_to_one")
assert audit.predicted.notna().sum() == len(pred)
audit["scored"] = audit.predicted.notna()
audit["false_alarm"] = audit.label.eq(0) & audit.predicted.eq(1)
summary = audit.groupby(["source", "label"]).agg(
    expected=("video_id", "size"), scored=("scored", "sum"), false_alarms=("false_alarm", "sum")
)
summary["coverage"] = summary.scored / summary.expected
normal = summary.xs(0, level="label").copy()
normal["false_positive_rate"] = normal.false_alarms / normal.scored.where(normal.scored.gt(0))
display(summary, normal)
display(audit.loc[~audit.scored, ["video_id", "source", "label"]])
```

Dùng `video_id` đối chiếu với `extraction_errors.csv` và
`missing_feature_videos.csv` của NB02. Với video thiếu đoạn nhưng không có
lỗi, kiểm tra video có đủ dài cho cửa sổ 2 giây, tracker có giữ ID đủ lâu
và mỗi cửa sổ có ít nhất hai cặp frame hợp lệ hay không. Ghi số video
không chấm được riêng. Với kết quả hiện tại, test có 15 video không chấm
được và 37 cảnh báo sai trên 56 video Normal có điểm. Nếu cần một ngưỡng
với ít cảnh báo sai hơn, chọn ngưỡng bằng các video Normal trên validation,
sau đó giữ cố định khi chấm trên một tập đánh giá độc lập.

### 2. Đo chi phí PCA và PCA ngẫu nhiên trên Gram

Trong NB03, Spark PCA và nhánh `rsvd` cùng fit ở 128 chiều rồi cắt các
tọa độ đầu cho các cấu hình nhỏ hơn. Vì vậy mỗi thuật toán chỉ có một
thời gian fit ở mỗi lượt đo. Gọi nhánh `rsvd` là **PCA ngẫu nhiên trên Gram**.

1. Chạy lại toàn bộ NB03 ba lần với cùng input, runtime và Spark master.
   Đặt `RETAIL_REDUCTION_DIR` khác nhau cho mỗi lượt để giữ CSV riêng.
2. Lấy `fit_seconds` và `peak_driver_tree_rss_mib` từ
   `spark_fit_resources.csv`. Lấy `export_seconds` và `parquet_mib` tại
   `k=128` từ `reduction_quality.csv`, lọc một hàng mỗi phương pháp
   vì số đo tài nguyên lặp lại ở các split. Thời gian export bao gồm bước
   ghi Parquet. Ghi median và khoảng min–max của ba lượt.
3. Nếu cần khảo sát theo số hàng, tạo các tập con 25%, 50% và 100% bằng
   cách lấy mẫu theo **video** từ manifest, giữ nguyên split, canh tỷ lệ
   nguồn và nhãn, rồi chạy NB02–NB03 cho từng tập. Kiểm tra mỗi tập còn
   đủ đoạn train để fit 128 chiều và ghi số hàng train thực tế. Giữ
   nguyên cấu hình Spark giữa các kích thước. Kết quả với `local[2]`
   mô tả hiệu năng một máy. Để đo hiệu năng cụm, cần chạy trên nhiều
   executor và đo cả tài nguyên của executor.

### 3. Kiểm tra AP qua nhiều seed

Dùng cùng output NB03 cho mọi lượt. Trong bản sao NB04, giữ lại ba cấu hình
ngay sau khi tạo `paths` từ manifest.

```python
keep = [("raw", feature_dim), ("pca", 32), ("pca", 128)]
paths = {key: paths[key] for key in keep}
```

Chạy đến hết phần so sánh validation cho các seed `42, 43, 44, 45, 46`.
Mỗi lần đổi `SEED` ở phần setup và dùng một thư mục `RETAIL_MODEL_DIR`
riêng, chẳng hạn `mil_seed_42`. Tổng hợp các CSV sau khi chạy.

```python
from pathlib import Path
import pandas as pd

runs = pd.concat([
    pd.read_csv(Path(f"mil_seed_{seed}") / "validation_comparison.csv").assign(seed=seed)
    for seed in (42, 43, 44, 45, 46)
])
display(runs.groupby(["method", "k"]).average_precision.agg(["mean", "std", "count"]))
paired = runs.pivot(index="seed", columns=["method", "k"], values="average_precision")
display((paired["pca", 128] - paired["raw", 1160]).describe())
```

Dùng chênh lệch AP theo từng seed để xem PCA 128 có cải thiện đều hay
phụ thuộc vào lượt chạy. Thử nhiều seed trên cùng split đo ảnh hưởng của
huấn luyện. Để đo khả năng tổng quát hóa theo nguồn, tạo thực nghiệm
riêng với một nguồn giữ trọn làm test, sau khi kiểm tra clip trùng giữa
hai nguồn, rồi fit lại NB03 chỉ trên train của thực nghiệm đó.

### 4. Baseline One-Class SVM

Chạy [NB05](notebooks/05-train-evaluate-one-class-svm.ipynb) sau NB03.
Trên Kaggle, gắn output NB03, ví dụ `retail_reduction_testk_218`, vào Inputs. Khi có nhiều bộ
output hoặc chạy cục bộ, đặt biến môi trường ở đầu notebook, trước phần
đọc dữ liệu.

```python
import os

os.environ["RETAIL_REDUCTION_DIR"] = "/duong/dan/toi/retail_reduction"
os.environ["RETAIL_OCSVM_DIR"] = "artifacts/retail_ocsvm"
```

NB05 dùng toàn bộ biểu diễn trong manifest NB03. Phần 1 fit One-Class SVM
trên các đoạn thuộc video Normal của train. Phần 2 fit riêng trên các
đoạn thuộc video Shoplifting của train. Phép chiếu lấy từ NB03, vốn fit
trên toàn bộ train. Với 9 cặp tham số mỗi biểu diễn, bộ output có 25
biểu diễn sẽ chạy 225 cấu hình cho mỗi phần. Notebook chọn cấu hình và
ngưỡng trên validation rồi xuất `test_comparison.csv`, dự đoán test và
mô hình cho từng phần. Khi so với MIL, dùng cùng danh sách video được
chấm và cùng cấp đánh giá video.

### NB03 dùng randomized SVD trực tiếp

[NB03 — Spark PCA và rSVD trực tiếp](notebooks/03-spark-pca-direct-rsvd.ipynb)
dùng cùng input của NB02 và xuất mặc định vào
`/kaggle/working/retail_reduction_direct`. Notebook giữ nguyên các mức
16, 32, 64, 128 và định dạng của bản NB03 dùng Gram. Spark PCA fit bằng
Spark ML, còn rSVD fit bằng scikit-learn trên driver với ma trận train
đã chuẩn hóa. Cả hai nhánh xuất phép chiếu bằng Spark.

Để so sánh kết quả downstream, gắn output mới vào NB04 và NB05, đặt
`RETAIL_REDUCTION_DIR` trỏ đến thư mục mới và dùng `RETAIL_MODEL_DIR` /
`RETAIL_OCSVM_DIR` riêng cho kết quả. Dùng cùng input NB02 và runtime
khi đo lại bản Gram và bản trực tiếp.

### NB03 so sánh cả ba cách tính PCA

[NB03 — Spark PCA, rSVD trực tiếp và PCA ngẫu nhiên trên Gram](notebooks/03-spark-pca-three-methods.ipynb)
fit cả ba nhánh trên cùng split train và cùng tham số chuẩn hóa. Notebook
xuất 13 biểu diễn gồm baseline và bốn mức 16, 32, 64, 128 cho mỗi cách.
Trong CSV và manifest, `pca` là Spark PCA, `rsvd` là rSVD trực tiếp,
và `rsvd_gram` là PCA ngẫu nhiên trên Gram.

Output mặc định là `/kaggle/working/retail_reduction_three_methods`.
Đặt `RETAIL_REDUCTION_DIR` tới thư mục này khi chạy NB04. Với bản NB05
đọc toàn bộ biểu diễn từ manifest, cấu hình tương tự sẽ thử 117 cặp
biểu diễn và siêu tham số cho mỗi lớp fit.
