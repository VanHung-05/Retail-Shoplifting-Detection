"""Compare local inference with the predictions exported by Notebook 04."""

import argparse
import importlib
import math
from pathlib import Path
import sys

import pandas as pd

from demo.inference import analyze_video, detector_device, detector_weights, load_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, help='Remap paths to this source/label/file tree.')
    parser.add_argument('--predictions', type=Path, help='Defaults to test_predictions.csv in the bundle.')
    parser.add_argument('--video-id', action='append', help='Limit to specified IDs. May be repeated.')
    parser.add_argument('--atol', type=float, default=0.005)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error('--atol must be finite and nonnegative.')

    bundle = load_bundle(args.bundle)
    feature, config, _, _ = bundle
    weights = detector_weights(feature)
    threshold = config['video_threshold']
    print('Detector device:', detector_device(), file=sys.stderr)
    for name, expected in feature.get('package_versions', {}).items():
        actual = importlib.import_module(name).__version__
        if actual != expected:
            print(f'{name}: NB02={expected}, demo={actual}', file=sys.stderr)

    reference = pd.read_csv(args.predictions or args.bundle / 'test_predictions.csv')
    manifest = pd.read_csv(args.manifest, usecols=['video_id', 'path', 'split'])
    selected = reference.merge(manifest, how='left', on='video_id', validate='one_to_one')
    if args.video_id:
        missing_ids = set(args.video_id) - set(selected.video_id)
        if missing_ids:
            parser.error(f'Unknown reference video IDs: {sorted(missing_ids)}')
        selected = selected.loc[selected.video_id.isin(args.video_id)]
    if selected.empty or not selected.split.eq('test').all():
        parser.error('Use a test prediction file and the split manifest from the same run.')

    rows = []
    for row in selected.itertuples(index=False):
        path = Path(row.path)
        if args.data_root is not None:
            path = args.data_root.joinpath(*path.parts[-3:])
        expected_score = None if pd.isna(row.score) else float(row.score)
        score, error, segment_count = None, '', None
        try:
            score, segments, _ = analyze_video(path, bundle, lambda *_: None, weights)
            segment_count = len(segments)
        except (ValueError, OSError, RuntimeError) as exc:
            error = str(exc)
        delta = abs(score - expected_score) if score is not None and expected_score is not None else None
        label = None if score is None else int(score >= threshold)
        reference_label = None if pd.isna(row.predicted) else int(row.predicted)
        matched = (not error and label == reference_label
                   and ((score is None and expected_score is None)
                        or (delta is not None and delta <= args.atol)))
        rows.append(dict(video_id=row.video_id, expected_score=expected_score, demo_score=score,
                         absolute_error=delta, expected_label=reference_label, demo_label=label,
                         segments=segment_count, matched=matched, error=error))

    report = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)
    print(f'{report.matched.sum()}/{len(report)} matched at atol={args.atol}: {args.output}')
    return 0 if report.matched.all() else 1


if __name__ == '__main__':
    raise SystemExit(main())
