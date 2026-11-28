"""Load the Notebook 04 bundle and score a video without Spark."""

import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from demo.features import FEATURE_DIM, FLOW_CHANNELS, extract_video

BUNDLE_FILES = ('mil.pt', 'preprocess.joblib', 'feature_config.json', 'model_config.json')
EXTRACTOR_SPEC = {
    'feature_method': 'farneback_hog_mean_std',
    'feature_dim': FEATURE_DIM,
    'feature_blocks': dict(flow_mean=256, flow_std=256, hog_mean=324, hog_std=324),
    'flow_channels': FLOW_CHANNELS,
    'tracker': 'bytetrack.yaml',
    'crop_size': [64, 64],
    'flow_grid': [8, 8],
    'confidence': .25,
    'min_box_px': 12,
    'min_flow_pairs': 2,
    'std_ddof': 0,
    'magnitude_pooling': 'magnitude_before_spatial_pool',
    'farneback': dict(pyr_scale=.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0),
    'hog': dict(win_size=[32, 32], block_size=[16, 16], block_stride=[8, 8],
                cell_size=[8, 8], bins=9, signed_gradient=False),
}


class MIL(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))


def load_bundle(path):
    path = Path(path)
    feature = json.loads((path / 'feature_config.json').read_text())
    config = json.loads((path / 'model_config.json').read_text())
    mismatches = [key for key, value in EXTRACTOR_SPEC.items() if feature.get(key) != value]
    if list(feature.get('feature_blocks', {})) != list(EXTRACTOR_SPEC['feature_blocks']):
        mismatches.append('feature_blocks order')
    if mismatches:
        raise ValueError(f'Cấu hình NB02 không khớp bộ trích xuất: {", ".join(mismatches)}')
    if feature['max_pair_gap_sec'] != max(.6, 2.5 / feature['sample_fps']):
        raise ValueError('Ngưỡng khoảng cách frame không khớp NB02.')
    if config.get('pooling') != 'topk_mean_logits' or config['top_k'] < 1:
        raise ValueError('Cấu hình MIL không tương thích.')
    prep = joblib.load(path / 'preprocess.joblib')
    dim = config['input_dim']
    expected_components = prep['components']
    if (prep['method'] != config['method'] or prep['k'] != dim
            or not np.isclose(prep['threshold'], config['video_threshold'])
            or prep['mean'].shape != (FEATURE_DIM,) or prep['std'].shape != (FEATURE_DIM,)
            or (expected_components is None and dim != FEATURE_DIM)
            or (expected_components is not None and expected_components.shape != (FEATURE_DIM, dim))):
        raise ValueError('Các file mô hình và tiền xử lý phải thuộc cùng một lượt NB04.')
    weights = torch.load(path / 'mil.pt', map_location='cpu', weights_only=True)
    if weights['input_dim'] != dim:
        raise ValueError('Số chiều của mil.pt không khớp model_config.json.')
    model = MIL(dim, config['hidden_dim'])
    model.load_state_dict(weights['state_dict'])
    return feature, config, prep, model.eval()


def detector_device():
    if torch.cuda.is_available():
        return 0
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def analyze_video(path, bundle, progress, weights):
    from ultralytics import YOLO

    feature = bundle[0]
    capture = cv2.VideoCapture(str(path))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError('Không đọc được video hoặc FPS không hợp lệ.')
    observations = {}

    def observe(index, seconds, boxes):
        observations[index] = (seconds, boxes)
        progress(min(.85, .85 * index / max(total_frames, 1)), 'Đang theo dõi người và đọc khung hình')

    rows = extract_video(
        str(path), YOLO(verified_weights(feature, weights)), device=detector_device(), on_frame=observe,
        **{key: feature[key] for key in ('sample_fps', 'window_sec', 'stride_sec', 'imgsz', 'max_people')},
    )
    if not rows:
        return None, pd.DataFrame(columns=['track_id', 'start', 'end', 'score']), observations
    progress(.9, 'Đang chuẩn hóa, chiếu và tính điểm MIL')
    score, segments = score_rows(rows, bundle)
    return score, segments.sort_values(['start', 'track_id']).reset_index(drop=True), observations



def score_rows(rows, bundle):
    _, config, prep, model = bundle
    features = np.stack([row['feature'] for row in rows]).astype(np.float64)
    z = np.divide(features - prep['mean'], prep['std'], out=np.zeros_like(features), where=prep['std'] != 0)
    if prep['components'] is not None:
        z = z @ prep['components']
    with torch.inference_mode():
        logits = model.net(torch.from_numpy(z.astype(np.float32))).flatten()
        score = logits.topk(min(config['top_k'], logits.numel())).values.mean().sigmoid().item()
        metadata = [{key: value for key, value in row.items() if key != 'feature'} for row in rows]
        segments = pd.DataFrame(metadata).assign(score=logits.sigmoid().numpy())
    return score, segments


def draw_overlays(frame, overlays, threshold):
    for track_id, (x1, y1, x2, y2), score in overlays:
        if score is None:
            color, label = (160, 160, 160), f'#{track_id}'
        else:
            color = (66, 76, 236) if score >= threshold else (88, 196, 50)
            label = f'#{track_id}  {score:.2f}'
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)


def render_video(source, output, segments, observations, threshold):
    import imageio_ffmpeg

    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    by_track = defaultdict(list)
    for row in segments.itertuples():
        by_track[row.track_id].append((row.start, row.end, row.score))
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-preset', 'fast', '-movflags', '+faststart', str(output),
    ]
    index = 0
    overlays = []
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE) as encoder:
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if index in observations:
                        seconds, boxes = observations[index]
                        overlays = []
                        for track_id, coords in boxes.items():
                            active = [score for start, end, score in by_track[track_id]
                                      if start - .001 <= seconds < end]
                            overlays.append((track_id, coords, max(active, default=None)))
                    draw_overlays(frame, overlays, threshold)
                    encoder.stdin.write(frame.tobytes())
                    index += 1
            except BrokenPipeError:
                pass
            finally:
                encoder.stdin.close()
            error = encoder.stderr.read().decode(errors='replace')
            if encoder.wait() or not index or not Path(output).is_file():
                raise RuntimeError(f'Không xuất được video H.264. {error.strip()}')
    finally:
        capture.release()


def detector_weights(config):
    return os.getenv('RETAIL_YOLO_WEIGHTS', config['detector'])


def verified_weights(config, weights):
    expected = config.get('detector_sha256')
    if expected is None:
        return weights
    path = Path(weights)
    if not path.is_file():
        raise FileNotFoundError(f'Cần file trọng số YOLO đã dùng trong NB02: {path}')
    with path.open('rb') as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(2**20), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'SHA-256 trọng số YOLO khác NB02: {path}')
    return str(path.resolve())
