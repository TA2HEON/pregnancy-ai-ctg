import argparse
import csv
import importlib.metadata
import json
import random
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from .data import (CHANNELS, CLASS_NAMES, FS, PREPROCESS_VERSION, WINDOW,
                   annotation_votes, consensus, load_config, load_dataset,
                   preprocess, read_record, sha256, step2_bounds, write_csv, write_json)
from .features import extract_features
from .model import ProbabilityModel, TinyCTGCNN


def build_neural_model(which, dropout):
    if which == 'cnn':
        return TinyCTGCNN(dropout)
    if which == 'patchtst':
        from .patchtst import CTGPatchTST
        return CTGPatchTST(dropout)
    raise ValueError(which)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_splits(y, seed, val_fraction=.2, test_fraction=.2):
    # Exactly ONE sample per record in this baseline. Split records BEFORE any
    # future augmentation/windowing. Do not reuse this as a random window split.
    remaining, test = train_test_split(np.arange(len(y)), test_size=test_fraction, stratify=y, random_state=seed)
    train, val = train_test_split(remaining, test_size=val_fraction/(1-test_fraction), stratify=y[remaining], random_state=seed+1)
    assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    return {'train': np.sort(train), 'validation': np.sort(val), 'test': np.sort(test)}


def prepare(config):
    output = Path(config['artifact_dir'])
    if (output / 'dataset_summary.json').exists():
        raise FileExistsError('Dataset already prepared. Use a new artifact_dir for changed rules.')
    votes = annotation_votes(config['annotations_path'], config['repeat_policy'])
    samples, features, labels, ids, manifest = [], [], [], [], []
    feature_names = None
    with zipfile.ZipFile(config['zip_path']) as archive:
        record_ids = sorted(int(Path(n).stem) for n in archive.namelist() if n.endswith('.hea'))
        if len(record_ids) != len(set(record_ids)):
            raise ValueError('Duplicate record IDs in archive')
        if set(votes) != set(record_ids):
            raise ValueError('Annotation and signal record ID sets differ')
        for rid in record_ids:
            v = votes[rid]
            label, reason = consensus(v, config['label_policy'], config['min_valid_experts'])
            row = {'record_id': rid, 'step': 2, 'normal_votes': v[1], 'suspicious_votes': v[2], 'pathological_votes': v[3],
                   'uninterpretable_votes': v[-1], 'valid_experts': sum(v[k] for k in [1,2,3]),
                   'label': '' if label is None else label, 'status': reason,
                   'start_sample': '', 'end_sample': '', 'boundary_source': '',
                   'fhr_valid_fraction': '', 'uc_valid_fraction': '', 'split': ''}
            if label is not None:
                raw, metadata = read_record(archive, rid)
                try:
                    start, end, boundary = step2_bounds(len(raw), metadata.get('Pos. II.st.', np.nan))
                except ValueError as e:
                    row['status'] = 'invalid_window: ' + str(e)
                else:
                    x, quality = preprocess(raw[start:end])
                    row.update(start_sample=start, end_sample=end, boundary_source=boundary, **quality)
                    if quality['fhr_valid_fraction'] < config['min_fhr_valid_fraction']:
                        row['status'] = 'insufficient_fhr'
                    elif quality['uc_valid_fraction'] < config['min_uc_valid_fraction']:
                        row['status'] = 'insufficient_uc'
                    else:
                        f, names = extract_features(x)
                        if feature_names is not None and names != feature_names:
                            raise AssertionError('Feature schema drift')
                        feature_names = names
                        samples.append(x); features.append(f); labels.append(label); ids.append(rid)
            manifest.append(row)
    if len(labels) < 30 or len(set(labels)) != 3:
        raise ValueError('Insufficient data/classes after filtering')
    y = np.array(labels, dtype=np.int64)
    ids = np.array(ids, dtype=np.int64)
    assert len(np.unique(ids)) == len(ids)
    splits = make_splits(y, config['seed'], config['validation_fraction'], config['test_fraction'])
    assignment = {int(ids[i]): split for split, indexes in splits.items() for i in indexes}
    for row in manifest:
        row['split'] = assignment.get(row['record_id'], '')
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'dataset.npz', x=np.stack(samples), features=np.stack(features), y=y, record_ids=ids, **splits)
    write_csv(output / 'manifest.csv', manifest)
    summary = {
        'config': config, 'preprocess_version': PREPROCESS_VERSION, 'class_names': CLASS_NAMES,
        'source_sha256': {k: sha256(config[k]) for k in ['zip_path','annotations_path']},
        'dataset_sha256': sha256(output / 'dataset.npz'), 'feature_names': feature_names,
        'raw_record_count': len(manifest), 'included_records': len(y),
        'status_counts': dict(Counter(r['status'] for r in manifest)),
        'class_counts': {CLASS_NAMES[k]: int((y==k).sum()) for k in range(3)},
        'split_counts': {s: {CLASS_NAMES[k]: int((y[ix]==k).sum()) for k in range(3)} for s,ix in splits.items()},
        'alignment': 'Step2 = [Pos. II.st. - 7200, Pos. II.st.); if position=-1, use [record_end-7200, record_end). Positions interpreted as zero-based offsets.',
        'exclusions_warning': 'Vote-tie and quality exclusions change the target population; not full-cohort clinical performance.',
        'split_warning': 'Record-level only; independent maternal identities across records are not supplied.',
    }
    write_json(output / 'dataset_summary.json', summary)
    print(json.dumps({k:summary[k] for k in ['included_records','status_counts','class_counts','split_counts']}, indent=2))


def metrics(y, probabilities):
    pred = probabilities.argmax(axis=1)
    report = classification_report(y, pred, labels=[0,1,2], target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    return {'n': len(y), 'accuracy': float(accuracy_score(y,pred)), 'macro_f1': float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
            'balanced_accuracy': float(np.mean([report[c]['recall'] for c in CLASS_NAMES])),
            'log_loss': float(log_loss(y, probabilities, labels=[0,1,2])),
            'confusion_matrix_true_rows_pred_columns': confusion_matrix(y,pred,labels=[0,1,2]).tolist(), 'per_class': report}


def predictions_file(path, ids, y, probs):
    rows = [{'record_id':int(rid),'true_class':CLASS_NAMES[int(label)],'predicted_class':CLASS_NAMES[int(p.argmax())],
             **{f'p_{c}':float(p[k]) for k,c in enumerate(CLASS_NAMES)}} for rid,label,p in zip(ids,y,probs)]
    write_csv(path, rows)


def torch_predict(model, x, device, batch_size=32):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0,len(x),batch_size):
            t = torch.from_numpy(x[start:start+batch_size]).to(device)
            result.append(torch.softmax(model(t),1).cpu().numpy())
    return np.concatenate(result)


def train(config, which, epoch_override=None, split_override=None, seed_override=None):
    run_seed = config['seed'] if seed_override is None else seed_override
    seed_all(run_seed)
    data, summary = load_dataset(config)
    # Check serialized inputs too, not only original source files.
    if sha256(Path(config['artifact_dir'])/'dataset.npz') != summary['dataset_sha256']:
        raise ValueError('Prepared dataset hash changed')
    out = Path(config['run_dir']) / which
    if out.exists():
        raise FileExistsError(f'{out} already exists; use --run-dir for a new experiment')
    out.mkdir(parents=True)
    x,y,features = data['x'],data['y'],data['features']
    splits = data if split_override is None else split_override
    tr,va,te = splits['train'],splits['validation'],splits['test']
    joined = np.concatenate([tr,va,te])
    if not np.array_equal(np.sort(joined), np.arange(len(y))):
        raise ValueError('Splits must partition the dataset exactly once')
    for ix in [tr,va,te]:
        if len(np.unique(y[ix])) != 3:
            raise ValueError('Every split must contain all three classes')
    counts = np.bincount(y[tr], minlength=3)
    weights = len(tr)/(3*counts)
    start = time.perf_counter()
    info = {'model':which,'seed':run_seed,'dataset_sha256':summary['dataset_sha256'], 'class_names':CLASS_NAMES,
            'split_record_ids': {name:data['record_ids'][ix].tolist() for name,ix in [('train',tr),('validation',va),('test',te)]},
            'evaluation_protocol': 'original_holdout' if split_override is None else 'supplied_disjoint_partition',
            'train_class_weights':weights.tolist(),'config':config,
            'versions':{p:importlib.metadata.version(p) for p in ['torch','numpy','scipy','scikit-learn','xgboost']}}
    if which in ['cnn', 'patchtst']:
        params = dict(config[which])
        if epoch_override is not None:
            params['epochs'] = epoch_override
        if params['epochs'] < 1:
            raise ValueError('epochs must be positive')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = build_neural_model(which, params['dropout']).to(device)
        if which == 'patchtst':
            info.update(initialization='random; no pretrained weights',
                        implementation='transformers.PatchTSTForClassification',
                        architecture=model.network.config.to_dict(),
                        transformers_version=importlib.metadata.version('transformers'))
        write_json(out/'experiment_plan.json', info)
        optimizer = torch.optim.AdamW(model.parameters(),lr=params['learning_rate'],weight_decay=params['weight_decay'])
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
        ds = TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(y[tr]))
        generator = torch.Generator().manual_seed(run_seed)
        loader = DataLoader(ds,batch_size=params['batch_size'],shuffle=True,num_workers=0,generator=generator)
        best = (-1., -float('inf')); stale=0; history=[]
        for epoch in range(1,params['epochs']+1):
            model.train(); losses=[]
            for xb,yb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb.to(device)),yb.to(device))
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step(); losses.append(float(loss.detach().cpu()))
            val_probs = torch_predict(model,x[va],device)
            vm = metrics(y[va],val_probs)
            history.append({'epoch':epoch,'train_weighted_loss':float(np.mean(losses)),'validation_macro_f1':vm['macro_f1'],'validation_log_loss':vm['log_loss']})
            print(f"epoch={epoch:03d} val_macro_f1={vm['macro_f1']:.4f} val_logloss={vm['log_loss']:.4f}",flush=True)
            score=(vm['macro_f1'],-vm['log_loss'])
            if score > best:
                best=score; stale=0
                checkpoint={'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'dropout':params['dropout'],
                            'model':which,'epoch':epoch,'dataset_sha256':summary['dataset_sha256'],'preprocess_version':PREPROCESS_VERSION}
                torch.save(checkpoint,out/'model.pt')
            else:
                stale+=1
            if stale>=params['patience']:
                break
        checkpoint=torch.load(out/'model.pt',map_location=device,weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        val_probs=torch_predict(model,x[va],device)
        test_probs=torch_predict(model,x[te],device)
        info.update(device=str(device),parameter_count=sum(p.numel() for p in model.parameters()),best_epoch=checkpoint['epoch'],epochs_run=len(history),training_parameters=params)
        write_csv(out/'history.csv',history)
    else:
        params = dict(config['xgboost'])
        model=XGBClassifier(**params,objective='multi:softprob',num_class=3,eval_metric='mlogloss',tree_method='hist',n_jobs=4,random_state=run_seed)
        model.fit(features[tr],y[tr],sample_weight=weights[y[tr]],eval_set=[(features[va],y[va])],verbose=False)
        # Export only trees through the validation-selected iteration. Otherwise
        # native booster users could accidentally execute extra stopped trees.
        best_iteration=int(model.best_iteration)
        booster=model.get_booster()[:best_iteration+1]
        # Python handles Unicode Windows paths reliably; some XGBoost native
        # file APIs do not. Use in-memory serialization on both save and load.
        (out/'model.json').write_bytes(booster.save_raw(raw_format='json'))
        import xgboost as xgb
        val_probs=booster.predict(xgb.DMatrix(features[va]))
        test_probs=booster.predict(xgb.DMatrix(features[te]))
        np.testing.assert_allclose(val_probs,model.predict_proba(features[va]),atol=1e-6)
        info.update(best_iteration=best_iteration,feature_count=features.shape[1],training_parameters=params)
        write_json(out/'feature_schema.json',{'names':summary['feature_names'],'preprocess_version':PREPROCESS_VERSION})
        history=model.evals_result()['validation_0']['mlogloss']
        write_csv(out/'history.csv',[{'iteration':i,'validation_log_loss':float(v)} for i,v in enumerate(history)])
        importance=booster.get_score(importance_type='gain')
        write_csv(out/'feature_importance.csv',[{'feature':name,'gain':float(importance.get(f'f{i}',0))} for i,name in enumerate(summary['feature_names'])])
    info['training_and_evaluation_seconds']=time.perf_counter()-start
    write_json(out/'run_metadata.json',info)
    results={'validation':metrics(y[va],val_probs),'test':metrics(y[te],test_probs),
             'interpretation':'Agreement with derived expert labels on one held-out split, not clinical safety or home-use validation. Outputs are uncalibrated model scores.'}
    write_json(out/'metrics.json',results)
    predictions_file(out/'test_predictions.csv',data['record_ids'][te],y[te],test_probs)
    print(which,json.dumps(results['test'],indent=2))
    return test_probs


def export_cnn(config, which='cnn'):
    import onnx
    import onnxruntime as ort
    data,summary=load_dataset(config)
    out=Path(config['run_dir'])/which
    checkpoint=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
    if checkpoint['dataset_sha256'] != summary['dataset_sha256']:
        raise ValueError('Checkpoint does not match dataset')
    model=build_neural_model(which, checkpoint['dropout'])
    model.load_state_dict(checkpoint['state_dict'])
    wrapped=ProbabilityModel(model).eval()
    example=torch.from_numpy(data['x'][data['validation'][:1]])
    if which == 'patchtst':
        from .patchtst import ExportPatchify
        with torch.inference_mode(): original = wrapped(example)
        model.network.model.patchifier = ExportPatchify()
        with torch.inference_mode(): adapted = wrapped(example)
        torch.testing.assert_close(original, adapted, rtol=0, atol=0)
    path=out/'model.onnx'
    torch.onnx.export(wrapped,example,str(path),input_names=['ctg'],output_names=['class_scores'],
                      dynamic_axes={'ctg':{0:'batch'},'class_scores':{0:'batch'}},opset_version=17,dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))
    options=ort.SessionOptions();options.intra_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    differences=[]
    for n in [1,4]:
        sample=data['x'][data['validation'][:n]]
        with torch.inference_mode(): expected=wrapped(torch.from_numpy(sample)).numpy()
        actual=session.run(None,{'ctg':sample})[0]
        differences.append(float(np.max(np.abs(actual-expected))))
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
    for _ in range(5): session.run(None,{'ctg':example.numpy()})
    durations=[]
    for _ in range(30):
        begin=time.perf_counter();session.run(None,{'ctg':example.numpy()});durations.append((time.perf_counter()-begin)*1000)
    contract={'research_only':True,'preprocess_version':PREPROCESS_VERSION,'input_name':'ctg','dtype':'float32',
              'shape':['batch',4,WINDOW],'sampling_hz':FS,'window_seconds':1800,'channel_order':CHANNELS,
              'class_order':CLASS_NAMES,'output':'Uncalibrated softmax scores; not clinical risk probabilities',
              'fhr_transform':'valid = finite AND 0 < FHR <= 250; if valid (FHR-140)/50 else 0',
              'uc_transform':'valid = finite AND 0 <= UC <= 200; all-zero/nonfinite UC window invalid; if valid UC/100 else 0',
              'mask_transform':'0 or 1, no interpolation, no smoothing',
              'min_fhr_valid_fraction':config['min_fhr_valid_fraction'],'min_uc_valid_fraction':config['min_uc_valid_fraction'],
              'insufficient_data':'Do not invoke classification until a complete 30-minute window is available and quality gates pass.',
              'unit_warning':'UC uses CTU device-relative units, not mmHg. New devices need validated scaling.',
              'alarm_policy':'Not implemented. No clinical alarm thresholds or emergency routing.',
              'model_bytes':path.stat().st_size,'max_abs_conversion_error':max(differences),
              'desktop_cpu_1thread_median_inference_ms':float(np.median(durations)),
              'benchmark_warning':'Desktop validation only; no phone, battery, BLE, background operation or NPU validation.'}
    write_json(out/'mobile_contract.json',contract)
    # Conversion fixtures contain validation data, not test data.
    np.savez(out/'conversion_fixture.npz',input=example.numpy(),output=session.run(None,{'ctg':example.numpy()})[0])
    print(json.dumps(contract,indent=2))


def compare(config):
    results=[]; hashes=set()
    for name in ['cnn','xgboost','patchtst']:
        path=Path(config['run_dir'])/name
        if not (path/'metrics.json').exists(): continue
        m=json.loads((path/'metrics.json').read_text(encoding='utf-8'))['test']
        meta=json.loads((path/'run_metadata.json').read_text(encoding='utf-8'));hashes.add(meta['dataset_sha256'])
        results.append({'model':name,'test_n':m['n'],'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],
                        'pathological_recall':m['per_class']['pathological']['recall']})
    if len(hashes)>1: raise ValueError('Cannot compare different data splits')
    if not results: raise ValueError('No models trained')
    write_json(Path(config['run_dir'])/'comparison.json',{'results':results,'scope':'One exploratory held-out split; no hyperparameter search, cross-validation or external validation.'})
    print(json.dumps(results,indent=2))


def predict(config, which, record, end_minutes=None):
    with zipfile.ZipFile(config['zip_path']) as archive:
        raw,meta=read_record(archive,record)
    if end_minutes is None:
        start,end,_=step2_bounds(len(raw),meta.get('Pos. II.st.',np.nan))
        mode='retrospective_step2'
    else:
        end=int(round(end_minutes*60*FS));start=end-WINDOW;mode='past_only_window'
        if start<0 or end>len(raw):
            raise ValueError('Requested end time must have a complete preceding 30-minute window within the recording')
    x,quality=preprocess(raw[start:end])
    result={'record_id':record,'mode':mode,'start_minutes':start/FS/60,'end_minutes':end/FS/60,**quality,'research_only':True}
    if quality['fhr_valid_fraction']<config['min_fhr_valid_fraction'] or quality['uc_valid_fraction']<config['min_uc_valid_fraction']:
        result['status']='insufficient_signal';print(json.dumps(result,indent=2));return result
    path=Path(config['run_dir'])/which
    modelmeta=json.loads((path/'run_metadata.json').read_text(encoding='utf-8'))
    for key in ['min_fhr_valid_fraction','min_uc_valid_fraction']:
        if modelmeta['config'][key]!=config[key]: raise ValueError('Prediction quality policy differs from training')
    if which in ['cnn','patchtst']:
        import onnxruntime as ort
        session=ort.InferenceSession(str(path/'model.onnx'),providers=['CPUExecutionProvider'])
        probs=session.run(None,{'ctg':x[None]})[0][0]
    else:
        import xgboost as xgb
        schema=json.loads((path/'feature_schema.json').read_text(encoding='utf-8'))
        f,names=extract_features(x)
        if names!=schema['names']: raise ValueError('Feature schema mismatch')
        model=xgb.Booster();model.load_model(bytearray((path/'model.json').read_bytes()))
        probs=model.predict(xgb.DMatrix(f[None]))[0]
    result.update(status='research_prediction',predicted_class=CLASS_NAMES[int(probs.argmax())],class_scores={c:float(probs[k]) for k,c in enumerate(CLASS_NAMES)},
                  interpretation='Model scores are not calibrated clinical probabilities. No alarm decision is made.')
    print(json.dumps(result,indent=2));return result


def main():
    parser=argparse.ArgumentParser(description='Research-only CTG CNN/XGBoost/PatchTST pipeline')
    parser.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'config.json'))
    parser.add_argument('--run-dir',help='Use a new output directory instead of overwriting a run')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare')
    p=sub.add_parser('train');p.add_argument('--model',choices=['cnn','xgboost','patchtst','both'],default='both');p.add_argument('--epochs',type=int)
    p=sub.add_parser('export');p.add_argument('--model',choices=['cnn','patchtst'],default='cnn')
    sub.add_parser('compare')
    p=sub.add_parser('predict');p.add_argument('--model',choices=['cnn','xgboost','patchtst'],default='cnn');p.add_argument('--record',type=int,required=True);p.add_argument('--end-minutes',type=float)
    args=parser.parse_args();config=load_config(args.config)
    if args.run_dir:config['run_dir']=str(Path(args.run_dir).resolve())
    if args.command=='prepare':prepare(config)
    elif args.command=='train':
        for model in (['cnn','xgboost'] if args.model=='both' else [args.model]):train(config,model,args.epochs)
        compare(config)
    elif args.command=='export':export_cnn(config,args.model)
    elif args.command=='compare':compare(config)
    elif args.command=='predict':predict(config,args.model,args.record,args.end_minutes)
