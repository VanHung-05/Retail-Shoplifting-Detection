"""Live, bounded-memory inference for a camera attached to the Streamlit host."""

from collections import defaultdict, deque
from threading import Event, Lock, Thread
from time import monotonic

import cv2

from demo.features import make_hog, segment_rows, track_frame
from demo.inference import detector_device, detector_weights, draw_overlays, score_rows, verified_weights


class LiveCamera:
    def __init__(self, index, bundle):
        self._stop = Event()
        self._lock = Lock()
        self._heartbeat = monotonic()
        self._snapshot = (None, ())
        self._error = None
        self._thread = Thread(target=self._run, args=(index, bundle), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def is_running(self):
        return self._thread.is_alive() and not self._stop.is_set()

    def snapshot(self, threshold):
        with self._lock:
            self._heartbeat = monotonic()
            frame, overlays = self._snapshot
            error = self._error
        if frame is not None:
            frame = frame.copy()
            draw_overlays(frame, overlays, threshold)
        return frame, overlays, error

    def _run(self, index, bundle):
        capture = None
        try:
            from ultralytics import YOLO

            capture = cv2.VideoCapture(index)
            if not capture.isOpened():
                raise RuntimeError('Không mở được camera. Kiểm tra quyền Camera và thiết bị đang sử dụng.')
            feature = bundle[0]
            detector = YOLO(verified_weights(feature, detector_weights(feature)))
            device = detector_device()
            hog = make_hog()
            tracks = defaultdict(deque)
            latest_scores = {}
            boxes = {}
            next_sample = next_score = 0
            started = monotonic()
            while not self._stop.is_set():
                with self._lock:
                    if monotonic() - self._heartbeat > 15:
                        break
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError('Camera ngừng trả khung hình.')
                t = monotonic() - started
                if t >= next_sample:
                    next_sample = t + 1 / feature['sample_fps']
                    crops = track_frame(frame, detector, device, feature['imgsz'], feature['max_people'])
                    boxes = {}
                    for track_id, (gray, coords) in crops.items():
                        tracks[track_id].append((t, gray, coords))
                        boxes[track_id] = coords
                    cutoff = t - feature['window_sec'] - feature['stride_sec']
                    for track_id in list(tracks):
                        items = tracks[track_id]
                        while items and items[0][0] < cutoff:
                            items.popleft()
                        if not items:
                            del tracks[track_id]
                    if t >= next_score:
                        next_score = t + feature['stride_sec']
                        rows = segment_rows({key: list(tracks[key]) for key in boxes},
                                            hog, feature['sample_fps'], feature['window_sec'],
                                            feature['stride_sec'])
                        latest_scores = {}
                        if rows:
                            _, scored = score_rows(rows, bundle)
                            latest_scores = scored.groupby('track_id').score.max().to_dict()
                overlays = [(key, coords, latest_scores.get(key)) for key, coords in boxes.items()]
                with self._lock:
                    self._snapshot = (frame, overlays)
        except Exception as error:
            with self._lock:
                self._error = str(error)
        finally:
            if capture is not None:
                capture.release()
