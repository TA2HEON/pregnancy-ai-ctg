"""Verify saved folds, metrics, checkpoint selection and restored inference."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from ctg.data import sha256,write_json
from ctg.binary_resnet import build_model
from evaluate_neural_local import validate_folds,scores
from evaluate_binary import evaluate

def run(root):
    r=Path(root);p=json.loads((r/'protocol.json').read_text(encoding='utf-8'))
    source=Path(__file__).parent/'artifacts/step2_plurality/dataset.npz'
    d=np.load(source);ids=d['record_ids'];y=(d['y']!=0).astype(int)
    assert sha256(source)==p['dataset_sha256']
    folds=validate_folds(ids,p['folds']);results=json.loads((r/'results.json').read_text(encoding='utf-8'))
    torch.set_num_threads(4);details=[]
    for name in ['xgboost']+p['models']:
        rows=list(csv.DictReader((r/f'{name}_oof_predictions.csv').open(encoding='utf-8-sig')))
        assert len(rows)==len(ids) and len({z['record_id'] for z in rows})==len(ids)
        np.testing.assert_array_equal([int(z['record_id']) for z in rows],ids)
        np.testing.assert_array_equal([int(z['true_class']) for z in rows],y)
        predicted=np.array([float(z['review_score']) for z in rows])
        assert evaluate(y,predicted)==results[name]['pooled']
        for k,f in enumerate(folds,1):
            assert all(int(rows[j]['fold'])==k for j in f['test'])
            if name=='xgboost':continue
            out=r/name/f'fold_{k}';h=list(csv.DictReader((out/'history.csv').open(encoding='utf-8-sig')))
            best=max(h,key=lambda z:(float(z['validation_macro_f1']),-float(z['validation_logloss'])))
            meta=json.loads((out/'training_metadata.json').read_text(encoding='utf-8'))
            assert meta['model_sha256']==sha256(out/'model.pt') and meta['split_record_ids']==p['folds'][k-1]
            cp=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
            assert cp['epoch']==int(best['epoch'])==meta['selected_epoch']
            model=build_model(name).eval();model.load_state_dict(cp['state_dict']);j=f['test'][0]
            with torch.inference_mode():value=float(torch.sigmoid(model(torch.from_numpy(d['x'][j:j+1])))[0])
            delta=abs(value-predicted[j])
            # CPU versus CUDA convolution numerical differences are expected.
            assert delta<.001 and (value>=.5)==(predicted[j]>=.5)
            if torch.cuda.is_available():
                actual=scores(model.to('cuda'),d['x'],f['test'],torch.device('cuda'))
                np.testing.assert_allclose(actual,predicted[f['test']],rtol=1e-6,atol=1e-7)
            details.append({'model':name,'fold':k,'epochs_run':len(h),'selected_epoch':cp['epoch'],
                'cpu_probe_absolute_score_difference':float(delta),'all_gpu_test_predictions_reproduced':torch.cuda.is_available()})
    write_json(r/'audit.json',{'passed':True,'unique_oof_records_per_model':len(ids),'metrics_recomputed':True,
        'cpu_probe_tolerance':.001,'fold_checks':details})
    print('PASS: folds, labels, metrics, selected checkpoints, CPU probes and available CUDA test predictions.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_dir');run(p.parse_args().run_dir)
