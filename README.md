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
bấm **Tạo video có khung theo dõi** để cập nhật bản phát lại.
Chọn **Camera trực tiếp** và bấm **Mở camera** để xem điểm cập nhật từ
camera của máy chạy demo. Trên macOS, cấp quyền Camera cho ứng dụng chạy
Streamlit (ví dụ Terminal) nếu hệ thống yêu cầu. Bấm **Dừng camera** khi xem xong.
Ngưỡng tô khung chỉ điều khiển phần hiển thị. Quyết định ở cấp video
dùng ngưỡng đã lưu từ validation NB04.

Demo dùng YOLOv8n, ByteTrack, Flow + HOG 1.160 chiều, phép chiếu từ NB04
và MIL top-k. Spark và Java chỉ cần cho NB03. Khung và điểm từng đoạn
giúp rà soát, do mô hình được huấn luyện với nhãn cấp video.
