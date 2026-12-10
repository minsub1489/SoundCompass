from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy import signal
from scipy.fft import dct
from scipy.io import wavfile
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 314
FS = 16_000
FRAME = FS // 100
DURATION = 2 * FS
LABELS = ('Footstep', 'Gunshot', 'Explosion')
LABEL_DIRS = dict(zip(LABELS, ('Footsteps', 'Gunshots', 'Explosions')))
CONDITIONS = {'clean': None, 'snr_plus5': 5, 'snr_minus5': -5}
POLICIES = {'direct': (0.0, 1), 'direction_first': (0.65, 2)}
DEADLINE = int(0.6 * FS)


def read_asset(path):
    rate, values = wavfile.read(path)
    if values.dtype != np.int16 or rate != 48_000:
        raise ValueError(f'Expected 48 kHz PCM16: {path}')
    return signal.resample_poly(values.astype(np.float64) / 32768.0, 1, 3, axis=0)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def trim_onset(values):
    region = values[:int(0.6 * FS)]
    blocks = np.sqrt(np.mean(region[:len(region) // 80 * 80].reshape(-1, 80) ** 2, axis=1))
    non_silent = np.flatnonzero(blocks >= np.max(blocks) * 10 ** (-24 / 20))
    return values[max(0, int(non_silent[0]) * 80 - FS // 100):]


def family_of(name, label):
    if label == 'Footstep':
        return name.rsplit('_', 1)[0]
    if label == 'Gunshot':
        return re.sub(r'_(?:LongBurst|ShortBurst|Burst)$', '', name)
    return name


def load_assets(root):
    assets = []
    for label in LABELS:
        for path in sorted((root / 'OneShots' / LABEL_DIRS[label]).glob('*.wav')):
            values = trim_onset(read_asset(path))
            assets.append(dict(path=str(path.relative_to(root)), name=path.stem, label=label,
                               family=family_of(path.stem, label),
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest(), values=values))
    assert Counter(item['label'] for item in assets) == {'Footstep': 24, 'Gunshot': 10, 'Explosion': 6}
    backgrounds = {}
    for path in sorted((root / 'Loops').glob('*.wav')):
        values = read_asset(path)
        backgrounds[path.stem] = np.column_stack([values] * 2) if values.ndim == 1 else values
    assert len(backgrounds) == 3
    return assets, backgrounds


def mel_bank():
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    hz = lambda mels: 700 * (10 ** (mels / 2595) - 1)
    centers = hz(np.linspace(mel(50), mel(7600), 32))
    freq = np.fft.rfftfreq(512, 1 / FS)
    weights = np.maximum(0, np.minimum(
        (freq[:, None] - centers[:-2]) / np.diff(centers)[:-1],
        (centers[2:] - freq[:, None]) / np.diff(centers)[1:]))
    return weights / weights.sum(axis=0)


BANK = mel_bank()
HANN = np.hanning(400)


def features(samples):
    if len(samples) < len(HANN):
        samples = np.pad(samples, (0, len(HANN) - len(samples)))
    samples = samples / max(rms(samples), 1e-5)
    frames = np.lib.stride_tricks.sliding_window_view(samples, len(HANN))[::160]
    power = np.abs(np.fft.rfft(frames * HANN, n=512)) ** 2
    bands = np.log(1e-7 + power @ BANK)
    coeffs = dct(bands, axis=1, norm='ortho')[:, :13]
    envelope = np.log(1e-6 + np.mean(frames ** 2, axis=1))
    active = coeffs[envelope >= envelope.max() - 6]
    half = min(8, len(coeffs))
    return np.concatenate([active.mean(axis=0), active.std(axis=0),
                           coeffs[:half].mean(axis=0), coeffs[-half:].mean(axis=0),
                           np.quantile(envelope, [0.25, 0.5, 0.75]), [np.std(envelope)]])


def fitted_model(items):
    examples, labels = [], []
    for item in items:
        values = item['values']
        for offset_ms in (0, 30, 60):
            padded = np.pad(values[:int(0.7 * FS)], (offset_ms * FS // 1000, FS // 2))
            for width_ms in (120, 180, 250, 350, 450, 600):
                examples.append(features(padded[:width_ms * FS // 1000]))
                labels.append(item['label'])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight='balanced', max_iter=1500))
    return model.fit(np.stack(examples), labels)


def gains(azimuth):
    ratio = np.clip((np.sin(np.radians(azimuth)) + 1) / 2, 0, 1)
    return np.sqrt([1 - ratio, ratio])


def scene(item, backgrounds, snr, azimuth, rng):
    onset = int(rng.integers(46, 71)) * FRAME + int(rng.integers(0, FRAME))
    target = np.zeros((DURATION, 2))
    wave = item['values'][:min(FS, DURATION - onset)].copy()
    wave /= max(rms(wave[:int(0.4 * FS)]), 1e-7)
    wave *= 10 ** (float(rng.uniform(-32, -22)) / 20)
    target[onset:onset + len(wave)] = wave[:, None] * gains(azimuth)
    bed = np.zeros_like(target)
    bed_name, offset = '', 0
    if snr is not None:
        bed_name = str(rng.choice(sorted(backgrounds)))
        full = backgrounds[bed_name]
        offset = int(rng.integers(0, len(full) - DURATION))
        bed = full[offset:offset + DURATION].copy()
        measure = slice(onset, onset + int(0.4 * FS))
        bed *= rms(target[measure]) / (max(rms(bed[measure]), 1e-7) * 10 ** (snr / 20))
    combined = target + bed
    gain = max(1.0, float(np.max(np.abs(combined))) / 0.95)
    return combined / gain, bed / gain, onset, bed_name, offset


def detect(stereo):
    energy = np.mean(stereo.reshape(-1, FRAME, 2) ** 2, axis=1)
    for index in range(22, len(energy) - 1):
        background = np.median(energy[index - 22:index - 2], axis=0)
        block = np.mean(energy[index:index + 2], axis=0)
        excess = np.maximum(block - background, 0)
        if not np.any((block > background * 10 ** (6 / 10)) & (excess > 10 ** (-50 / 10))):
            continue
        balance = (excess[1] - excess[0]) / max(float(excess.sum()), 1e-12)
        side = 'R' if balance > 0.15 else 'L' if balance < -0.15 else 'U'
        return (index + 2) * FRAME, side
    return None, 'U'


def classify(model, stereo, marker, side):
    if marker is None:
        return []
    center = stereo.mean(axis=1)
    mono = stereo[:, 1] if side == 'R' else stereo[:, 0] if side == 'L' else center
    ticks = list(range(marker + FS // 10, min(marker + DEADLINE, len(stereo)) + 1, FS // 20))
    X = np.stack([features(mono[max(0, marker - FS // 20, tick - FS // 2):tick]) for tick in ticks])
    scores = model.predict_proba(X)
    return [(tick, str(model.classes_[probs.argmax()]), float(probs.max())) for tick, probs in zip(ticks, scores)]


def first_type(trace, floor, streak):
    prev, run = None, 0
    for tick, label, confidence in trace:
        if confidence < floor:
            prev, run = None, 0
            continue
        run = run + 1 if prev == label else 1
        prev = label
        if run >= streak:
            return tick, label, confidence
    return None, '', None


def millis(tick, onset):
    return None if tick is None else round((tick - onset) * 1000 / FS, 2)


def export_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    assets, backgrounds = load_assets(source)
    groups = [item['family'] for item in assets]
    labels = [item['label'] for item in assets]
    folds = [set() for _ in range(4)]
    split_rng = np.random.default_rng(SEED)
    for label in LABELS:
        families = sorted({item['family'] for item in assets if item['label'] == label})
        for i, family in enumerate(split_rng.permutation(families)):
            folds[i % len(folds)].add(family)
    rows, trace_rows, control_rows, demos = [], [], [], []
    for fold, heldout in enumerate(folds, start=1):
        train = [i for i, family in enumerate(groups) if family not in heldout]
        test = [i for i, family in enumerate(groups) if family in heldout]
        assert not (set(groups[i] for i in train) & set(groups[i] for i in test))
        assert set(labels[i] for i in train) == set(labels[i] for i in test) == set(LABELS)
        model = fitted_model([assets[idx] for idx in train])
        for idx in test:
            item = assets[idx]
            for condition_id, (condition, snr) in enumerate(CONDITIONS.items()):
                for repeat in range(2):
                    trial = f'{item["name"]}:{condition}:{repeat + 1}'
                    rng = np.random.default_rng(SEED + idx * 100 + condition_id * 10 + repeat)
                    side = 'L' if (idx + repeat) % 2 == 0 else 'R'
                    azimuth = (30 if ((idx // 2) + repeat) % 2 == 0 else 60) * (-1 if side == 'L' else 1)
                    stereo, bed, onset, bed_name, offset = scene(item, backgrounds, snr, azimuth, rng)
                    detected, predicted_side = detect(stereo)
                    trace = classify(model, stereo, detected, predicted_side)
                    control_tick, control_side = detect(bed)
                    control_trace = classify(model, bed, control_tick, control_side)
                    control_rows.append(dict(trial=trial, fold=fold, condition=condition, background=bed_name,
                                             duration_s=2, direction_trigger=int(control_tick is not None),
                                             direct_icon=int(first_type(control_trace, *POLICIES['direct'])[0] is not None),
                                             direction_first_icon=int(first_type(control_trace, *POLICIES['direction_first'])[0] is not None)))
                    event_ms = millis(detected, onset)
                    in_window = event_ms is not None and 0 <= event_ms <= 600
                    decisions = {name: first_type(trace, *parameters) for name, parameters in POLICIES.items()}
                    base = dict(trial=trial, asset=item['name'], family=item['family'], fold=fold,
                                condition=condition, expected_label=item['label'], expected_side=side,
                                azimuth_deg=azimuth, background=bed_name, background_offset=offset,
                                onset_sample=onset, detected_ms=event_ms, detected_in_window=int(in_window),
                                first_side=predicted_side if detected is not None else '',
                                side_correct=int(in_window and predicted_side == side))
                    for name, (tick, predicted, score) in decisions.items():
                        elapsed = millis(tick, onset)
                        outcome = ('correct' if item['label'] == predicted else 'wrong') if (
                            in_window and elapsed is not None and 0 <= elapsed <= 600) else 'no_type'
                        rows.append(dict(**base, policy=name, type_ms=elapsed, first_type=predicted,
                                         confidence=round(score, 5) if score is not None else None, outcome=outcome))
                    trace_rows.extend(dict(trial=trial, elapsed_ms=millis(tick, onset), top_label=label,
                                           confidence=round(score, 5)) for tick, label, score in trace)
                    if (condition == 'clean' and in_window and predicted_side == side
                            and decisions['direct'][1] != item['label']
                            and decisions['direction_first'][1] == item['label']
                            and millis(decisions['direction_first'][0], onset) <= 600):
                        demos.append((base, stereo, decisions))
    export_csv(output / 'trials.csv', rows)
    export_csv(output / 'scores.csv', trace_rows)
    export_csv(output / 'controls.csv', control_rows)
    export_csv(output / 'assets.csv', [
        {**{k: v for k, v in x.items() if k != 'values'},
         'test_fold': next(r['fold'] for r in rows if r['asset'] == x['name'])} for x in assets])
    summary = {
        'host': platform.platform(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
        'seed': SEED, 'sample_rate': FS, 'assets': len(assets), 'families': len(set(groups)),
        'rows': {}, 'class': {}, 'confusion': {}, 'controls': {}, 'folds': {},
    }
    for name in POLICIES:
        summary['rows'][name] = {}
        for condition in ('all', *CONDITIONS):
            subset = [row for row in rows if row['policy'] == name and (
                condition == 'all' or row['condition'] == condition)]
            typed = [x['type_ms'] for x in subset if x['outcome'] != 'no_type']
            directional = [x['detected_ms'] for x in subset if x['detected_in_window']]
            summary['rows'][name][condition] = dict(
                n=len(subset), correct=sum(x['outcome'] == 'correct' for x in subset),
                wrong=sum(x['outcome'] == 'wrong' for x in subset),
                no_type=sum(x['outcome'] == 'no_type' for x in subset),
                typed_median=round(float(np.median(typed)), 2) if typed else None,
                typed_p90=round(float(np.quantile(typed, .9)), 2) if typed else None,
                detected=sum(x['detected_in_window'] for x in subset),
                side_correct=sum(x['side_correct'] for x in subset),
                early_trigger=sum(x['detected_ms'] is not None and x['detected_ms'] < 0 for x in subset),
                cue_median=round(float(np.median(directional)), 2) if directional else None)
        summary['class'][name] = {
            label: dict(Counter(row['outcome'] for row in rows if row['policy'] == name and row['expected_label'] == label))
            for label in LABELS}
        summary['confusion'][name] = {label: dict(Counter(row['first_type'] if row['outcome'] != 'no_type' else 'no_type'
            for row in rows if row['policy'] == name and row['expected_label'] == label)) for label in LABELS}
    for condition in CONDITIONS:
        controls = [row for row in control_rows if row['condition'] == condition]
        summary['controls'][condition] = dict(n=len(controls), **{
            key: sum(r[key] for r in controls) for key in ('direction_trigger', 'direct_icon', 'direction_first_icon')})
    for fold in range(1, 5):
        unique = {r['asset']: r for r in rows if r['fold'] == fold}
        summary['folds'][fold] = dict(assets=len(unique), classes=dict(Counter(x['expected_label'] for x in unique.values())),
                                      families=sorted(set(x['family'] for x in unique.values())))
    reference = np.array([0.25, 0.5, -0.75])
    summary['front_back_pcm_identical'] = all(
        np.array_equal(np.rint(reference[:, None] * gains(angle) * 32767).astype(np.int16),
                       np.rint(reference[:, None] * gains(np.copysign(180.0 - abs(angle), angle)) * 32767).astype(np.int16))
        for angle in (-60, -30, 30, 60))
    if demos:
        base, pcm, decisions = min(demos, key=lambda x: abs(millis(x[2]['direction_first'][0], x[0]['onset_sample']) - 250))
        wavfile.write(output / 'icon_replay.wav', FS, np.rint(pcm * 32767).astype(np.int16))
        summary['demo'] = {
            **base, 'duration_s': 2,
            'policies': {name: {'ms': millis(tick, base['onset_sample']), 'label': label, 'confidence': score}
                         for name, (tick, label, score) in decisions.items()},
        }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('input'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    run(args.input, args.output)
