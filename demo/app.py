"""Local Streamlit dashboard for reviewing retail video."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import altair as alt
import cv2
import streamlit as st

from demo.camera import LiveCamera
from demo.inference import BUNDLE_FILES, analyze_video, detector_weights, load_bundle, render_video

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv('RETAIL_MODEL_DIR', str(ROOT / 'artifacts' / 'retail_mil_models_v2')))

st.set_page_config(page_title='Retail Video Review', page_icon='🎬', layout='wide')
st.markdown(
    """
    <style>
    .block-container {max-width: 1240px; padding-top: 2.4rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        border: 1px solid #284454; border-radius: 12px; padding: 1rem 1.15rem;
        background: #132938;
    }
    [data-testid="stCaptionContainer"] {color: #a9bccb;}
    h1 {letter-spacing: -0.035em;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title('Retail Video Review')
st.caption('Phân tích video cửa hàng · Flow + HOG · Multiple Instance Learning')
opencv_ready = hasattr(cv2, 'HOGDescriptor')
if not opencv_ready:
    version = getattr(cv2, '__version__', 'không xác định')
    st.error(f'OpenCV {version} thiếu HOGDescriptor. Cài OpenCV 4 rồi khởi động lại demo.')
    st.code('.venv/bin/python -m pip install -r demo/requirements.txt', language='bash')

missing = [name for name in BUNDLE_FILES if not (MODEL_DIR / name).is_file()]
bundle_key = () if missing else tuple((MODEL_DIR / name).stat().st_mtime_ns for name in BUNDLE_FILES)


@st.cache_resource
def model_bundle(directory, revision):
    return load_bundle(directory)


def annotated_mp4(source_bytes, segments, observations, threshold):
    with TemporaryDirectory(prefix='retail-render-') as tmp:
        source, output = Path(tmp) / 'input.mp4', Path(tmp) / 'review.mp4'
        source.write_bytes(source_bytes)
        render_video(source, output, segments, observations, threshold)
        return threshold, output.read_bytes()


with st.sidebar:
    st.header('Mô hình')
    if missing:
        st.warning('Chưa có đủ bộ mô hình NB04')
        st.code(str(MODEL_DIR), language=None)
        st.write('File cần bổ sung')
        for name in missing:
            st.text(name)
    else:
        try:
            bundle = model_bundle(str(MODEL_DIR), bundle_key)
        except Exception as error:
            st.error(f'Không nạp được bộ mô hình: {error}')
            st.stop()
        config = bundle[1]
        st.write(f"**{config['method'].upper()} · {config['input_dim']} chiều**")
        st.caption(f"Ngưỡng cấp video từ validation: {config['video_threshold']:.4f}")

mode = st.radio('Nguồn video', ('Tải video', 'Camera trực tiếp'), horizontal=True)
overlay_threshold = st.sidebar.slider(
    'Ngưỡng tô khung theo điểm đoạn', 0.0, 1.0, 0.5, 0.01,
    key='overlay_threshold',
    help='Áp dụng cho cảnh báo theo đoạn. Phân loại toàn video dùng ngưỡng từ validation.',
)
camera = st.session_state.get('live_camera')

if mode == 'Camera trực tiếp':
    st.subheader('Camera trực tiếp')
    st.caption('Dùng camera gắn với máy đang chạy Streamlit. Khung xám xuất hiện khi track chưa đủ dữ liệu để tính điểm.')
    threshold = overlay_threshold
    start_col, stop_col = st.columns(2)
    running = camera is not None and camera.is_running()
    if start_col.button('Mở camera', type='primary', disabled=running or bool(missing) or not opencv_ready):
        st.session_state['live_camera'] = LiveCamera(0, bundle)
        st.rerun()
    if stop_col.button('Dừng camera', disabled=camera is None):
        camera.stop()
        del st.session_state['live_camera']
        st.rerun()

    @st.fragment(run_every=0.2)
    def live_view():
        current = st.session_state.get('live_camera')
        if current is None:
            return
        frame, tracks, error = current.snapshot(threshold)
        if error:
            st.error(error)
        elif frame is None:
            st.info('Đang mở camera và nạp mô hình.')
        else:
            scores = [score for _, _, score in tracks if score is not None]
            alerts = sum(score >= threshold for score in scores)
            metrics = st.columns(4)
            metrics[0].metric('Điểm đoạn cao nhất', f'{max(scores):.3f}' if scores else '—')
            metrics[1].metric('Track đang thấy', len(tracks))
            metrics[2].metric('Track có điểm', len(scores))
            metrics[3].metric('Track đạt ngưỡng', alerts)

            feed, details = st.columns([3, 2], gap='large')
            with feed:
                st.image(frame, channels='BGR', use_container_width=True)
            with details:
                st.subheader('Điểm theo track')
                if tracks:
                    ordered = sorted(tracks, key=lambda item: -item[2] if item[2] is not None else 1)
                    st.dataframe([
                        {
                            'Track': track_id,
                            'Điểm đoạn': f'{score:.3f}' if score is not None else '—',
                            'Trạng thái': (
                                'Đang chờ dữ liệu' if score is None
                                else 'Cần rà soát' if score >= threshold else 'Dưới ngưỡng'
                            ),
                        }
                        for track_id, _, score in ordered
                    ], hide_index=True, use_container_width=True)
                else:
                    st.caption('Chưa thấy track trong khung hình.')

    live_view()
    st.stop()

if camera is not None:
    camera.stop()
    del st.session_state['live_camera']

def process_upload(upload, bundle, threshold, progress):
    source_bytes = upload.getvalue()
    with TemporaryDirectory(prefix='retail-demo-') as tmp:
        video_path = Path(tmp) / 'input.mp4'
        video_path.write_bytes(source_bytes)
        result = analyze_video(video_path, bundle, progress, detector_weights(bundle[0]))

    entry = {'result': result}
    _, segments, observations = result
    progress(0.97, 'Đang tạo video phát lại')
    try:
        entry['annotated'] = annotated_mp4(source_bytes, segments, observations, threshold)
    except Exception as error:
        entry['playback_error'] = f'Không dựng được bản phát lại H.264: {error}'
    return entry


with st.container(border=True):
    st.subheader('Video đầu vào')
    uploads = st.file_uploader(
        'Chọn một hoặc nhiều video MP4', type=['mp4'], accept_multiple_files=True,
    )
    st.caption('Video được xử lý lần lượt theo thứ tự trong danh sách tải lên.')
    if missing:
        st.info('Đặt bốn file xuất từ NB04 vào thư mục mô hình để bật phân tích.')

if st.session_state.get('upload_bundle_revision') != bundle_key:
    st.session_state['upload_results'] = {}
    st.session_state['upload_bundle_revision'] = bundle_key

results = st.session_state['upload_results']
files = {upload.file_id: upload for upload in uploads}
for file_id in results.keys() - files.keys():
    del results[file_id]

if not uploads:
    st.stop()

if not missing and opencv_ready:
    pending = [upload for upload in uploads if upload.file_id not in results]
    if pending:
        bar = st.progress(0.0, text='Đang chuẩn bị phân tích')
        try:
            for index, upload in enumerate(pending):
                prefix = f'{index + 1}/{len(pending)} · {upload.name}'

                def report(fraction, message):
                    bar.progress((index + fraction) / len(pending), text=f'{prefix} · {message}')

                report(0.0, 'Đang mở video')
                try:
                    results[upload.file_id] = process_upload(upload, bundle, overlay_threshold, report)
                except Exception as error:
                    results[upload.file_id] = {'analysis_error': f'Phân tích thất bại: {error}'}
                report(1.0, 'Đã xử lý' if 'result' in results[upload.file_id] else 'Phân tích thất bại')
        finally:
            bar.empty()

video_threshold = bundle[1]['video_threshold'] if not missing else None
rows = []
for index, (file_id, upload) in enumerate(files.items(), start=1):
    entry = results.get(file_id, {})
    result = entry.get('result')
    score = result[0] if result is not None else None
    if 'analysis_error' in entry:
        label = 'Lỗi phân tích'
    elif result is None:
        label = 'Chưa xử lý'
    elif score is None:
        label = 'Không đủ dữ liệu'
    else:
        label = 'Cần xem lại' if score >= video_threshold else 'Dưới ngưỡng'
    rows.append({'STT': index, 'Video': upload.name, 'Nhãn': label, 'Điểm video': score})

st.subheader('Danh sách video')
st.dataframe(rows, hide_index=True, use_container_width=True, column_config={
    'Điểm video': st.column_config.NumberColumn(format='%.3f'),
})

options = {
    file_id: f"{row['STT']}. {row['Video']} · {row['Nhãn']}"
    for file_id, row in zip(files, rows)
}
selected_id = st.selectbox('Chọn video để xem chi tiết', list(options), format_func=options.__getitem__)
upload = files[selected_id]
entry = results.get(selected_id, {})
result = entry.get('result')
if 'analysis_error' in entry:
    st.error(entry['analysis_error'])
    if st.button('Thử lại video này'):
        del results[selected_id]
        st.rerun()

if result is None:
    if upload.size:
        st.video(upload.getvalue(), format='video/mp4')
    st.stop()

score, segments, observations = result
if score is None:
    st.warning('Video đã xử lý. Không có đoạn-người đủ điều kiện chấm điểm.')

with st.sidebar:
    if st.button('Áp dụng ngưỡng cho video đang xem'):
        with st.spinner('Đang xuất video H.264…'):
            try:
                entry['annotated'] = annotated_mp4(
                    upload.getvalue(), segments, observations, overlay_threshold,
                )
                entry.pop('playback_error', None)
            except Exception as error:
                entry['playback_error'] = f'Không dựng được bản phát lại H.264: {error}'

if 'playback_error' in entry:
    st.warning(entry['playback_error'])


def show_playback(upload, annotated, threshold):
    st.subheader('Phát lại video')
    if annotated is None:
        st.video(upload.getvalue(), format='video/mp4')
        return

    rendered_threshold, video_bytes = annotated
    if rendered_threshold != threshold:
        st.sidebar.caption(f'Bản phát lại hiện dùng ngưỡng {rendered_threshold:.2f}.')
    st.video(video_bytes, format='video/mp4')
    st.download_button('Tải MP4 có khung', video_bytes, f'{Path(upload.name).stem}-review.mp4', 'video/mp4')
    st.caption('Đỏ: đạt ngưỡng đoạn. Xanh: dưới ngưỡng đoạn. Xám: chưa có điểm. Bản xuất không có âm thanh.')


if score is None:
    show_playback(upload, entry.get('annotated'), overlay_threshold)
    st.stop()

st.subheader('Kết quả phân tích')
metrics = st.columns(4)
metrics[0].metric('Điểm video', f'{score:.3f}')
metrics[1].metric('Phân loại', 'Cần xem lại' if score >= video_threshold else 'Dưới ngưỡng')
metrics[2].metric('Track có điểm', segments.track_id.nunique())
metrics[3].metric('Đoạn-người', len(segments))
st.caption('Điểm đoạn giúp chọn vị trí cần rà soát. Nhãn dùng để huấn luyện và đánh giá ở cấp video.')

left, right = st.columns([3, 2], gap='large')
with left:
    show_playback(upload, entry.get('annotated'), overlay_threshold)

with right:
    st.subheader('Điểm theo thời gian')
    timeline = segments.groupby('start', as_index=False).score.max()
    line = alt.Chart(timeline).mark_line(color='#56ded1', point=True).encode(
        x=alt.X('start:Q', title='Bắt đầu cửa sổ (giây)'),
        y=alt.Y('score:Q', title='Điểm cao nhất', scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip('start:Q', title='Giây', format='.2f'),
                 alt.Tooltip('score:Q', title='Điểm', format='.3f')],
    )
    rule = alt.Chart(alt.Data(values=[{'threshold': overlay_threshold}])).mark_rule(
        color='#ff8b84', strokeDash=[5, 4]
    ).encode(y='threshold:Q')
    st.altair_chart((line + rule).properties(height=235), use_container_width=True)

st.subheader('Đoạn cần rà soát')
only_flagged = st.checkbox('Chỉ hiện đoạn đạt ngưỡng tô khung')
table = segments.loc[segments.score >= overlay_threshold] if only_flagged else segments
table = table.sort_values('score', ascending=False)[['track_id', 'start', 'end', 'score']]
st.dataframe(table, hide_index=True, use_container_width=True, column_config={
    'track_id': 'Track',
    'start': st.column_config.NumberColumn('Bắt đầu (s)', format='%.2f'),
    'end': st.column_config.NumberColumn('Kết thúc (s)', format='%.2f'),
    'score': st.column_config.NumberColumn('Điểm đoạn', format='%.3f'),
})
st.download_button('Tải bảng điểm CSV', table.to_csv(index=False).encode(), f'{Path(upload.name).stem}-segments.csv', 'text/csv')
