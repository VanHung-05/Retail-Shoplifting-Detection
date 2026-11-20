"""Flow + HOG extraction matching Notebook 02, with a sampled-frame overlay hook."""

from collections import defaultdict

import cv2
import numpy as np

FLOW_CHANNELS = ['fx', 'fy', 'magnitude', 'divergence']
FLOW_DIM = len(FLOW_CHANNELS) * 8 * 8
HOG_DIM = 324
FEATURE_DIM = 2 * (FLOW_DIM + HOG_DIM)
assert FEATURE_DIM == 1160

def make_hog():
    hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
    if hog.getDescriptorSize() != HOG_DIM:
        raise RuntimeError('OpenCV tạo vector HOG khác kích thước 324 của NB02.')
    return hog


def track_frame(frame, detector, device, imgsz, max_people):
    result = detector.track(frame, classes=[0], tracker='bytetrack.yaml', persist=True,
                            conf=.25, imgsz=imgsz, device=device, verbose=False)[0]
    crops = {}
    if result.boxes is None or result.boxes.id is None:
        return crops
    height, width = frame.shape[:2]
    for box, track_id in list(zip(result.boxes.xyxy.cpu().numpy(),
                                  result.boxes.id.int().cpu().tolist()))[:max_people]:
        x1, y1, x2, y2 = np.round(box).astype(int)
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 - x1 < 12 or y2 - y1 < 12:
            continue
        gray = cv2.resize(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (64, 64))
        crops[int(track_id)] = (gray, tuple(map(int, (x1, y1, x2, y2))))
    return crops


def extract_video(path, detector, device='cpu', sample_fps=5, window_sec=2,
                  stride_sec=1, imgsz=416, max_people=8, on_frame=None):
    cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps<=0: cap.release();return []
    step=max(1,round(fps/sample_fps)); tracks=defaultdict(list); frame_idx=0
    # Tracker giữ ID qua các frame được lấy mẫu; không dùng kết quả nhãn video trong extraction.
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if frame_idx%step:
                frame_idx+=1;continue
            t=frame_idx/fps
            crops = track_frame(frame, detector, device, imgsz, max_people)
            for track_id, (gray, coords) in crops.items():
                tracks[track_id].append((t, gray, coords))
            tracked_boxes = {track_id: coords for track_id, (_, coords) in crops.items()}
            if on_frame is not None:
                on_frame(frame_idx, t, tracked_boxes)
            frame_idx+=1
    finally:
        cap.release()
    return segment_rows(tracks, make_hog(), sample_fps, window_sec, stride_sec)


def segment_rows(tracks, hog, sample_fps, window_sec, stride_sec):
    rows=[]
    max_gap = max(0.6, 2.5 / sample_fps)
    for track_id, items in tracks.items():
        if len(items) < 3 or items[-1][0] - items[0][0] + 1e-6 < window_sec:
            continue
        timestamps = np.array([item[0] for item in items])
        descriptors = np.zeros((len(items) - 1, FLOW_DIM), dtype=np.float32)
        valid_pairs = np.diff(timestamps) <= max_gap
        for index in np.flatnonzero(valid_pairs):
            first, second = items[index:index + 2]
            flow = cv2.calcOpticalFlowFarneback(first[1], second[1], None, .5, 3, 15, 3, 5, 1.2, 0)
            fx, fy = flow[:, :, 0], flow[:, :, 1]
            divergence = np.gradient(fx, axis=1) + np.gradient(fy, axis=0)
            channels = [fx, fy, np.linalg.norm(flow, axis=2), divergence]
            descriptors[index] = np.concatenate([
                cv2.resize(channel, (8, 8), interpolation=cv2.INTER_AREA).ravel()
                for channel in channels
            ])

        hog_by_frame = np.stack([
            hog.compute(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)).ravel()
            for _, gray, _ in items
        ])
        window_count = int(np.floor((timestamps[-1] - timestamps[0] - window_sec + 1e-6) / stride_sec)) + 1
        for window_index in range(window_count):
            start = timestamps[0] + window_index * stride_sec
            end = start + window_sec
            left, right = timestamps.searchsorted([start, end])
            if right - left < 3:
                continue
            pairs = valid_pairs[left:right - 1]
            if pairs.sum() < 2:
                continue
            flow_window = descriptors[left:right - 1][pairs]
            hog_window = hog_by_frame[left:right]
            feature = np.concatenate([
                flow_window.mean(axis=0), flow_window.std(axis=0),
                hog_window.mean(axis=0), hog_window.std(axis=0),
            ]).astype(np.float32, copy=False)
            rows.append(dict(track_id=track_id, start=round(start, 3), end=round(end, 3),
                             feature=feature, box=[int(coord) for coord in items[right - 1][2]]))
    return rows
