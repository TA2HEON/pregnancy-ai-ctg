"""Offline TabICLv2 evaluation: unchanged records, nested feature selection, local CPU."""
import argparse
import csv
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import time

os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'

import numpy as np
import torch
from sklearn.metrics import log_loss
from tabicl import TabICLClassifier
from threadpoolctl import threadpool_limits
from ctg.data import load_config,load_dataset,sha256,write_json,write_csv
from evaluate_neural_local import validate_folds,publish
from search_local_models import metrics,threshold_choice

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'runs/broad_nested_local_v1'
PRETRAINED=ROOT/'artifacts/pretrained/tabicl-v2'
GROUPS=['basic_stats18','no_event26','all34','events175']
NETWORK_ATTEMPTS=[]


def disable_network():
    def denied(*args,**kwargs):
        NETWORK_ATTEMPTS.append('blocked')
        raise RuntimeError('Network connections are disabled during CTG fitting and evaluation')
    socket.socket.connect=denied
    socket.socket.connect_ex=denied
    socket.create_connection=denied


def model(seed):
    return TabICLClassifier(model_path=PRETRAINED/'tabicl-classifier-v2-20260212.ckpt',
        checkpoint_version='tabicl-classifier-v2-20260212.ckpt',allow_auto_download=False,
        device='cpu',n_estimators=8,batch_size=1,n_jobs=8,use_amp=False,use_fa3=False,
        offload_mode=False,random_state=seed,kv_cache=False)


def select(y,probabilities):
    losses={g:float(log_loss(y,probabilities[:,i])) for i,g in enumerate(GROUPS)}
    selected=min(GROUPS,key=lambda g:losses[g])
    return dict(feature=selected,validation_logloss=losses,
                secondary_threshold=threshold_choice(y,probabilities[:,GROUPS.index(selected)]))


def load_inputs():
    data,summary=load_dataset(load_config(ROOT/'config.json'))
    source=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'))
    assert source['dataset_sha256']==summary['dataset_sha256']
    features=np.load(SOURCE/'features.npz')
    np.testing.assert_array_equal(features['record_ids'],data['record_ids'])
    np.testing.assert_array_equal(features['y'],(data['y']!=0).astype(int))
    provenance=json.loads((PRETRAINED/'provenance.json').read_text())
    assert sha256(PRETRAINED/provenance['filename'])==provenance['sha256']
    return data,summary,source,features,provenance


def run(root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():raise FileExistsError('Use a fresh output folder')
    disable_network();torch.set_num_threads(8)
    state=dict(status='preparing',started_at=time.time(),completed_runs=0,total_runs=80,
        message='TabICLv2 · PC CPU · 네트워크 연결 차단 · 사전학습 모델 실행',current='',fits=[],results={})
    publish(root,state)
    try:
        data,summary,source,features,provenance=load_inputs()
        ids=data['record_ids'];y=(data['y']!=0).astype(int);lookup={int(r):i for i,r in enumerate(ids)}
        folds=validate_folds(ids,source['folds'])
        write_json(root/'protocol.json',dict(dataset_sha256=summary['dataset_sha256'],source_sha256=summary['source_sha256'],
            feature_cache_sha256=sha256(SOURCE/'features.npz'),source_protocol_sha256=sha256(SOURCE/'protocol.json'),
            source=str(SOURCE),folds=source['folds'],inner_folds=source['inner_folds'],groups=GROUPS,
            feature_names={g:source['feature_names'][g] for g in GROUPS},checkpoint=provenance,
            parameters=model(42).get_params() | {'model_path':str(PRETRAINED/provenance['filename'])},
            primary='validation_selected_half',secondary=['validation_selected_tuned','equal_blend_half',*GROUPS],
            selection='Select feature set by minimum pooled three-fold inner OOF logloss. Primary threshold fixed at 0.5. Secondary threshold selected only on inner OOF using fixed 0.30..0.70 grid.',
            learning='Pretrained weights fixed. fit stores training examples and fits feature preprocessors; predict performs in-context learning. No gradient fine-tuning or epochs.',
            preprocessing='Unchanged CTG waveform/masks and labels; only deterministic cached statistical features used. TabICL built-in feature preprocessing fit on training examples only. No waveform interpolation.',
            deployment='CPU only after earlier GPU compatibility failure. Explicit local checkpoint, automatic download disabled, HF offline and outbound sockets disabled in fitting/evaluation process.',
            limitations='Repeatedly inspected internal cohort. 175 features is above the documented 2..100-column pretraining range; inner training has 249/250 examples, below the documented 300-row pretraining minimum. Neither implies guaranteed failure; results are empirical.',
            code_sha256=sha256(__file__),versions={k:importlib.metadata.version(k) for k in ['tabicl','torch','numpy','scikit-learn']},
            reference_urls=['https://github.com/soda-inria/tabicl','https://arxiv.org/abs/2602.11139','https://huggingface.co/jingang/TabICL']))
        state['status']='training';publish(root,state)
        with threadpool_limits(limits=8):
            for k,plan in enumerate(source['inner_folds'],1):
                out=root/f'fold_{k}';out.mkdir();dev=np.array([lookup[r] for r in plan['development_ids']])
                position={int(ids[j]):i for i,j in enumerate(dev)};p=np.full((len(dev),len(GROUPS)),np.nan)
                for col,group in enumerate(GROUPS):
                    for inner,split in enumerate(plan['splits'],1):
                        tr=np.array([lookup[r] for r in split['train']]);va=np.array([lookup[r] for r in split['validation']])
                        assert not set(tr)&set(va) and not set(np.r_[tr,va])&set(folds[k-1]['test'])
                        state['current']=f'{group} · 외부 {k}/5 · 내부 {inner}/3';publish(root,state)
                        started=time.time();m=model(6000+k*10+inner);m.fit(features[group][tr],y[tr])
                        assert m.classes_.tolist()==[0,1]
                        pred=m.predict_proba(features[group][va])[:,1]
                        assert np.isfinite(pred).all();p[[position[int(ids[j])] for j in va],col]=pred
                        state['completed_runs']+=1;state['fits'].append(dict(fold=k,id=f'inner_{inner}',family='TabICLv2',feature=group,
                            accuracy=float(np.mean((pred>=.5)==y[va])),threshold=.5,seconds=time.time()-started));publish(root,state)
                        print(f'TabICLv2 {group} outer={k} inner={inner} seconds={time.time()-started:.1f}',flush=True)
                        del m;gc.collect()
                assert np.isfinite(p).all();np.savez_compressed(out/'inner_oof.npz',record_ids=ids[dev],y=y[dev],probabilities=p)
                selection=select(y[dev],p);write_json(out/'selection.json',selection)
                artifacts=[]
                for group in GROUPS:
                    state['current']=f'{group} · 외부 {k}/5 · 개발 기록 {len(dev)}개를 학습 예시로 저장';publish(root,state)
                    m=model(7000+k);m.fit(features[group][dev],y[dev]);path=out/(group+'.pkl')
                    m.save(path,save_model_weights=False,save_training_data=True,save_kv_cache=False)
                    artifacts.append(dict(feature=group,path=path.name,sha256=sha256(path),context_record_ids=ids[dev].tolist(),
                        seed=7000+k,parameter_count=sum(v.numel() for v in m.model_.parameters())))
                    state['completed_runs']+=1;publish(root,state);del m;gc.collect()
                write_json(out/'models.json',artifacts)
        lock={str(p.relative_to(root)):sha256(p) for p in root.glob('fold_*/*') if p.suffix in ['.pkl','.json']}
        write_json(root/'selection_lock.json',lock)
        state.update(status='evaluating',current='모든 특징 선택 완료 · 외부 테스트 평가',message='모든 예시 저장과 선택 완료. 468개 기록을 외부 5분할로 평가합니다.');publish(root,state)
        predictions={g:np.full(len(ids),np.nan) for g in GROUPS};fold_ids=np.zeros(len(ids),int)
        selected=np.full(len(ids),np.nan);thresholds=np.full(len(ids),np.nan)
        with threadpool_limits(limits=8):
            for k,fold in enumerate(folds,1):
                out=root/f'fold_{k}';selection=json.loads((out/'selection.json').read_text());te=fold['test'];fold_ids[te]=k
                for group in GROUPS:
                    state['current']=f'{group} · 외부 테스트 {k}/5';publish(root,state)
                    m=TabICLClassifier.load(out/(group+'.pkl'),device='cpu')
                    predictions[group][te]=m.predict_proba(features[group][te])[:,1];del m;gc.collect()
                selected[te]=predictions[selection['feature']][te];thresholds[te]=selection['secondary_threshold']
        predictions['validation_selected_half']=selected;predictions['validation_selected_tuned']=selected
        predictions['equal_blend_half']=np.mean([predictions[g] for g in GROUPS],axis=0)
        for name,p in predictions.items():
            assert np.isfinite(p).all();tt=thresholds if name=='validation_selected_tuned' else np.full(len(ids),.5)
            pred=(p>=tt).astype(int);result=metrics(y,p,pred)
            result['fold_accuracy']=[float(np.mean(pred[fold['test']]==y[fold['test']])) for fold in folds]
            state['results'][name]=result
            write_csv(root/(name+'_oof_predictions.csv'),[dict(record_id=int(r),fold=int(fold_ids[j]),true_class=int(y[j]),
                review_score=float(p[j]),threshold=float(tt[j]),predicted_class=int(pred[j])) for j,r in enumerate(ids)])
        assert all(sha256(root/p)==digest for p,digest in lock.items())
        assert not NETWORK_ATTEMPTS
        write_json(root/'results.json',state['results'])
        write_json(root/'audit.json',dict(passed=True,test_once_per_method=True,all_records=468,selection_lock_unchanged=True,
            checkpoint_sha256=sha256(PRETRAINED/provenance['filename']),outbound_connection_attempts=len(NETWORK_ATTEMPTS),
            context_fits=80,gradient_updates=0))
        state.update(status='complete',finished_at=time.time(),current='평가 완료',message='TabICLv2 로컬 CPU 평가 완료');publish(root,state)
        html=(ROOT/'tabicl_dashboard.html').read_text(encoding='utf-8').replace('const FROZEN=null;',
            'const FROZEN='+json.dumps(state,ensure_ascii=False).replace('</','<\\/')+';')
        (root/'snapshot.html').write_text(html,encoding='utf-8')
        print(json.dumps(state['results'],indent=2),flush=True)
    except BaseException as exc:
        state.update(status='failed',message=f'{type(exc).__name__}: {exc}');publish(root,state);raise


def audit(root):
    root=Path(root).resolve();disable_network();torch.set_num_threads(8)
    data,summary,source,features,provenance=load_inputs();ids=data['record_ids'];y=(data['y']!=0).astype(int)
    protocol=json.loads((root/'protocol.json').read_text());assert protocol['dataset_sha256']==summary['dataset_sha256']
    assert protocol['feature_cache_sha256']==sha256(SOURCE/'features.npz') and protocol['checkpoint']==provenance
    folds=validate_folds(ids,source['folds']);lookup={int(r):j for j,r in enumerate(ids)};seen=[];max_error=0.;count=0
    predictions={g:np.full(len(ids),np.nan) for g in GROUPS};selected=np.full(len(ids),np.nan);thresholds=np.full(len(ids),np.nan)
    with threadpool_limits(limits=8):
        for k,(fold,plan) in enumerate(zip(folds,source['inner_folds']),1):
            out=root/f'fold_{k}';dev=np.array([lookup[r] for r in plan['development_ids']]);te=fold['test'];seen+=ids[te].tolist()
            assert not set(dev)&set(te) and set(np.r_[dev,te])==set(range(len(ids)))
            val_ids=[]
            for split in plan['splits']:
                a,b=set(split['train']),set(split['validation']);assert not a&b and a|b==set(ids[dev]);val_ids+=split['validation']
            assert len(val_ids)==len(set(val_ids))==len(dev)
            inner=np.load(out/'inner_oof.npz');np.testing.assert_array_equal(inner['record_ids'],ids[dev]);np.testing.assert_array_equal(inner['y'],y[dev])
            selection=select(y[dev],inner['probabilities']);assert selection==json.loads((out/'selection.json').read_text())
            for artifact in json.loads((out/'models.json').read_text()):
                assert set(artifact['context_record_ids'])==set(ids[dev]);path=out/artifact['path'];assert sha256(path)==artifact['sha256']
                m=TabICLClassifier.load(path,device='cpu');assert m.allow_auto_download is False and m.device=='cpu'
                g=artifact['feature'];predictions[g][te]=m.predict_proba(features[g][te])[:,1];count+=1;del m;gc.collect()
            selected[te]=predictions[selection['feature']][te];thresholds[te]=selection['secondary_threshold']
    assert len(seen)==len(set(seen))==len(ids)
    predictions.update(validation_selected_half=selected,validation_selected_tuned=selected,equal_blend_half=np.mean([predictions[g] for g in GROUPS],axis=0))
    stored=json.loads((root/'results.json').read_text())
    for name,p in predictions.items():
        rows=list(csv.DictReader((root/(name+'_oof_predictions.csv')).open(encoding='utf-8-sig')))
        assert len(rows)==len({r['record_id'] for r in rows})==len(ids)
        for r in rows:
            j=lookup[int(r['record_id'])];t=thresholds[j] if name=='validation_selected_tuned' else .5
            assert int(r['true_class'])==y[j] and float(r['threshold'])==t and int(r['predicted_class'])==int(p[j]>=t)
            assert int(r['record_id']) in source['folds'][int(r['fold'])-1]['test']
            np.testing.assert_allclose(float(r['review_score']),p[j],atol=1e-7,rtol=1e-7)
            max_error=max(max_error,abs(p[j]-float(r['review_score'])))
        t=thresholds if name=='validation_selected_tuned' else .5
        computed=metrics(y,p,(p>=t).astype(int));assert all(computed[key]==stored[name][key] for key in computed)
    lock=json.loads((root/'selection_lock.json').read_text());assert all(sha256(root/p)==digest for p,digest in lock.items())
    assert not NETWORK_ATTEMPTS
    result=dict(passed=True,models_reloaded=count,unique_test_records=468,feature_selections_reproduced=True,
        metrics_recomputed=True,max_prediction_difference=float(max_error),outbound_connection_attempts=0,
        pretrained_checkpoint_unchanged=True,selection_lock_unchanged=True)
    write_json(root/'independent_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args();audit(args.output) if args.audit_only else run(args.output)
