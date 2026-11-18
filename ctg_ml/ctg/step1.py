"""Conservative full Step 1 windows for a training-only augmentation experiment."""
import zipfile
import numpy as np
from .data import WINDOW, annotation_votes, consensus, preprocess, read_record, step2_bounds
from .features import extract_features


def step1_bounds(sample_count, second_stage_position):
    step2_start, _, source = step2_bounds(sample_count, second_stage_position)
    start = step2_start - WINDOW
    if start < 0:
        raise ValueError('No complete 30-minute Step 1 before Step 2; exclude partial/ambiguous alignment')
    return start, step2_start, source


def prepare_step1(config, record_ids):
    votes = annotation_votes(config['annotations_path'], config['repeat_policy'], step=1)
    samples, features, labels, ids, manifest = [], [], [], [], []
    with zipfile.ZipFile(config['zip_path']) as archive:
        for rid in record_ids:
            rid = int(rid)
            v = votes[rid]
            label, status = consensus(v, config['label_policy'], config['min_valid_experts'])
            row = {'record_id': rid, 'step': 1, 'normal_votes': v[1], 'suspicious_votes': v[2],
                   'pathological_votes': v[3], 'uninterpretable_votes': v[-1],
                   'label': label if label is not None else '', 'status': status,
                   'start_sample': '', 'end_sample': '', 'boundary_source': '',
                   'fhr_valid_fraction': '', 'uc_valid_fraction': ''}
            if label is not None:
                raw, meta = read_record(archive, rid)
                try:
                    start, end, source = step1_bounds(len(raw), meta.get('Pos. II.st.', np.nan))
                except ValueError:
                    row['status'] = 'no_complete_step1'
                else:
                    x, quality = preprocess(raw[start:end])
                    row.update(start_sample=start, end_sample=end, boundary_source=source, **quality)
                    if quality['fhr_valid_fraction'] < config['min_fhr_valid_fraction']:
                        row['status'] = 'insufficient_fhr'
                    elif quality['uc_valid_fraction'] < config['min_uc_valid_fraction']:
                        row['status'] = 'insufficient_uc'
                    else:
                        f, _ = extract_features(x)
                        samples.append(x); features.append(f); labels.append(label); ids.append(rid)
            manifest.append(row)
    if not ids:
        raise ValueError('No eligible Step 1 windows')
    return {'x': np.stack(samples), 'features': np.stack(features), 'y': np.array(labels),
            'record_ids': np.array(ids)}, manifest


def training_additions(step1_ids, fold):
    selected = np.flatnonzero(np.isin(step1_ids, fold['train']))
    if set(step1_ids[selected]) & (set(fold['validation']) | set(fold['test'])):
        raise ValueError('Step 1 record leakage')
    return selected
