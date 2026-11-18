import csv
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

FS = 4
WINDOW = 30 * 60 * FS
CLASS_NAMES = ['normal', 'suspicious', 'pathological']
CHANNELS = ['fhr', 'uc', 'fhr_valid', 'uc_valid']
PREPROCESS_VERSION = '4hz-fixedscale-masks-v1'


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    for key in ['zip_path', 'annotations_path', 'artifact_dir', 'run_dir']:
        p = Path(config[key]).expanduser()
        config[key] = str(p.resolve() if p.is_absolute() else (path.parent / p).resolve())
    if config['label_policy'] not in ['plurality', 'strict_majority']:
        raise ValueError('Unsupported label_policy')
    if config['repeat_policy'] not in ['first', 'last']:
        raise ValueError('Unsupported repeat_policy')
    if not 1 <= config['min_valid_experts'] <= 9:
        raise ValueError('min_valid_experts must be 1..9')
    for k in ['min_fhr_valid_fraction', 'min_uc_valid_fraction']:
        if not 0 <= config[k] <= 1:
            raise ValueError(k)
    a, b = config['validation_fraction'], config['test_fraction']
    if not (0 < a < 1 and 0 < b < 1 and a + b < 1):
        raise ValueError('Invalid split fractions')
    return config


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError('Cannot write empty CSV without a schema')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def annotation_votes(path, repeat_policy='first', step=2):
    if step not in [1, 2, 3]:
        raise ValueError('Only CTG morphology steps 1, 2, 3 are supported')
    chosen = {}
    with open(path, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            row = {k: int(v.strip()) for k, v in row.items()}
            if row['expert_id'] not in range(1, 10):
                raise ValueError('Unexpected expert ID')
            if row[f'eval_step{step}'] not in [-1, 1, 2, 3]:
                raise ValueError('Unexpected annotation value')
            key = row['rec_id'], row['expert_id']
            if key not in chosen or repeat_policy == 'last':
                chosen[key] = row[f'eval_step{step}']
    records = {}
    for (rid, expert), label in chosen.items():
        records.setdefault(rid, Counter())[label] += 1
    return records


def consensus(votes, policy, min_experts):
    counts = np.array([votes.get(k, 0) for k in [1, 2, 3]])
    valid = int(counts.sum())
    if valid < min_experts:
        return None, 'too_few_valid_experts'
    winners = np.flatnonzero(counts == counts.max())
    if len(winners) != 1:
        return None, 'vote_tie'
    if policy == 'strict_majority' and counts.max() * 2 <= valid:
        return None, 'no_strict_majority'
    return int(winners[0]), 'included'


def read_record(archive, rid):
    matches = [n for n in archive.namelist() if n.endswith('/' + str(rid) + '.hea') or n == str(rid) + '.hea']
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one header for {rid}')
    name = matches[0]
    lines = archive.read(name).decode().splitlines()
    head = lines[0].split()
    if int(head[1]) != 2 or float(head[2]) != FS:
        raise ValueError('Only 2-channel 4 Hz WFDB format is supported')
    digital = np.frombuffer(archive.read(name[:-4] + '.dat'), dtype='<i2')
    if digital.size != int(head[3]) * 2:
        raise ValueError('Signal/header size mismatch')
    signal = digital.reshape(-1, 2).astype(np.float32)
    for ch, line in enumerate(lines[1:3]):
        fields = line.split()
        if fields[1] != '16' or fields[-1] != ['FHR', 'UC'][ch]:
            raise ValueError('Unsupported format or channel ordering')
        gain = re.fullmatch(r'([\d.]+)(?:\((-?\d+)\))?/\S+', fields[2])
        if gain is None:
            raise ValueError('Unsupported gain field')
        baseline = float(gain[2]) if gain[2] else float(fields[4])
        signal[:, ch] = (signal[:, ch] - baseline) / float(gain[1])
    meta = {}
    for line in lines[3:]:
        m = re.match(r'#(.+?)\s+(-?\d+(?:\.\d+)?|nan)\s*$', line)
        if m:
            meta[m[1].strip()] = float(m[2])
    return signal, meta


def step2_bounds(sample_count, second_stage_position):
    if not np.isfinite(second_stage_position):
        raise ValueError('Missing second-stage boundary')
    if second_stage_position == -1:
        # No stage II: use the end of the stored stage-I recording. This is an
        # explicit alignment convention, recorded in the manifest for auditing.
        end = sample_count
        source = 'record_end_no_stage2'
    elif 0 <= second_stage_position <= sample_count and second_stage_position == int(second_stage_position):
        end = int(second_stage_position)
        source = 'Pos. II.st.'
    else:
        raise ValueError('Invalid second-stage boundary')
    if end < WINDOW:
        raise ValueError('Insufficient stage-I data for a complete 30-minute window')
    return end - WINDOW, end, source


def preprocess(raw):
    """Fixed engineering transforms, identical at training and inference.

    No interpolation, smoothing, or population-fitted normalization. Masks
    preserve missing samples. Bounds are artifact filters, not clinical rules.
    UC zeros remain valid unless the ENTIRE window is zero/nonfinite.
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (WINDOW, 2):
        raise ValueError(f'Expected {WINDOW} x 2 (30 min at 4 Hz), got {raw.shape}')
    fhr, uc = raw.T
    fm = np.isfinite(fhr) & (fhr > 0) & (fhr <= 250)
    um = np.isfinite(uc) & (uc >= 0) & (uc <= 200)
    if not np.any(um & (uc > 0)):
        um[:] = False
    x = np.stack([
        np.where(fm, (fhr - 140) / 50, 0),
        np.where(um, uc / 100, 0),
        fm.astype(np.float32), um.astype(np.float32)
    ]).astype(np.float32)
    quality = {'fhr_valid_fraction': float(fm.mean()), 'uc_valid_fraction': float(um.mean())}
    return x, quality


def load_dataset(config):
    path = Path(config['artifact_dir'])
    summary = json.loads((path / 'dataset_summary.json').read_text(encoding='utf-8'))
    for key in ['label_policy', 'repeat_policy', 'min_valid_experts', 'min_fhr_valid_fraction', 'min_uc_valid_fraction', 'seed', 'validation_fraction', 'test_fraction']:
        if summary['config'][key] != config[key]:
            raise ValueError(f'Dataset/config mismatch for {key}; prepare a new artifact directory')
    for key in ['zip_path', 'annotations_path']:
        if sha256(config[key]) != summary['source_sha256'][key]:
            raise ValueError(f'Source changed: {key}; rebuild dataset')
    if summary['preprocess_version'] != PREPROCESS_VERSION:
        raise ValueError('Preprocessing version changed; rebuild dataset')
    if sha256(path / 'dataset.npz') != summary['dataset_sha256']:
        raise ValueError('Prepared dataset changed; rebuild dataset')
    return np.load(path / 'dataset.npz', allow_pickle=False), summary
