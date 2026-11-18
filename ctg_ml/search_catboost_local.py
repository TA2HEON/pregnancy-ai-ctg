"""Final predefined extension: CatBoost plus existing classical inner OOF candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import time
from pathlib import Path
import joblib
import numpy as np
import catboost
from threadpoolctl import threadpool_limits
from ctg.data import sha256,write_json,write_csv
from evaluate_neural_local import publish,validate_folds
import search_local_models as search

ROOT=Path(__file__).resolve().parent
original_estimator=search.estimator


def estimator(spec,seed):
    if spec['family']!='catboost':return original_estimator(spec,seed)
    return catboost.CatBoostClassifier(**spec['params'],loss_function='Logloss',verbose=False,
        auto_class_weights='Balanced' if spec['balanced'] else None,random_seed=seed,thread_count=2,
        task_type='CPU',allow_writing_files=False)


search.estimator=estimator


def run(root,source):
    root=Path(root).resolve();source=Path(source).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():raise FileExistsError('New output required')
    base=json.loads((source/'protocol.json').read_text(encoding='utf-8'));fdata=np.load(source/'features.npz')
    ids=fdata['record_ids'];y=fdata['y'];lookup={int(r):i for i,r in enumerate(ids)}
    extra=[]
    for feature in ['basic_stats18','no_event26','all34','events175']:
        for depth in [3,5,7]:
            for balanced in [False,True]:
                extra.append(dict(id=f'c{len(base["candidates"])+len(extra):03d}',family='catboost',feature=feature,balanced=balanced,
                    params=dict(iterations=600,depth=depth,learning_rate=.03,l2_leaf_reg=5.)))
    specs=base['candidates']+extra;folds=validate_folds(ids,base['folds'])
    protocol=dict(dataset_sha256=base['dataset_sha256'],source_protocol_sha256=sha256(source/'protocol.json'),
        code_sha256=sha256(__file__),extension_candidates=extra,folds=base['folds'],inner_folds=base['inner_folds'],
        selection=base['selection'],primary='ensemble_tuned',local_only=True,catboost_version=catboost.__version__,
        note='Reuse prior classical inner OOF only; no prior outer scores used in selection. No waveform or label changes.')
    write_json(root/'protocol.json',protocol)
    state=dict(status='training',started_at=time.time(),completed_runs=0,total_runs=5*len(extra),
        current='',message='로컬 CPU · CatBoost 24개 설정 · 기존 모델과 내부 예측 앙상블',fits=[],results={});publish(root,state)
    try:
        with threadpool_limits(limits=1):
            for k,plan in enumerate(base['inner_folds'],1):
                out=root/f'fold_{k}';out.mkdir();dev=np.array([lookup[r] for r in plan['development_ids']]);positions={int(ids[j]):i for i,j in enumerate(dev)}
                splits=[(np.array([positions[r] for r in split['train']]),np.array([positions[r] for r in split['validation']])) for split in plan['splits']]
                previous=np.load(source/f'fold_{k}/inner_oof.npz');np.testing.assert_array_equal(previous['record_ids'],ids[dev])
                matrix=np.full((len(dev),len(specs)),np.nan);matrix[:,:len(base['candidates'])]=previous['probabilities'];records=[]
                state['current']=f'외부 분할 {k}/5 · CatBoost 내부 검증';publish(root,state)
                with ThreadPoolExecutor(max_workers=6) as pool:
                    jobs=[pool.submit(search.candidate_cv,spec,fdata[spec['feature']][dev],y[dev],splits,2000+k*10) for spec in extra]
                    for future in as_completed(jobs):
                        candidate,p,row=future.result();matrix[:,int(candidate[1:])]=p;records.append(row)
                        state['completed_runs']+=1;state['fits'].append(dict(fold=k,**row));publish(root,state)
                        print(f'CatBoost fold={k} {len(records)}/{len(extra)}',flush=True)
                np.savez_compressed(out/'inner_oof.npz',record_ids=ids[dev],y=y[dev],probabilities=matrix)
                write_csv(out/'inner_scores.csv',records);selection=search.choose_models(specs,matrix,y[dev]);write_json(out/'selection.json',selection)
                used=sorted(set(np.flatnonzero(selection['ensemble_weights']).tolist()+[selection['single_index'],selection['loss_single_index']]))
                state['current']=f'외부 분할 {k}/5 · {len(used)}개 선택 모델 재학습';publish(root,state);artifacts=[]
                for i in used:
                    model=search.fit_model(specs[i],fdata[specs[i]['feature']],y,dev,3000+k);path=out/(specs[i]['id']+'.joblib');joblib.dump(model,path)
                    artifacts.append(dict(id=specs[i]['id'],sha256=sha256(path),train_ids=ids[dev].tolist()))
                write_json(out/'models.json',artifacts)
        lock={str(p.relative_to(root)):sha256(p) for p in root.glob('fold_*/*') if p.suffix in ['.json','.joblib']}
        write_json(root/'selection_lock.json',lock);state.update(status='evaluating',current='선택 완료 · 외부 테스트 평가');publish(root,state)
        outputs={name:[] for name in ['ensemble_tuned','single_tuned','ensemble_half','single_logloss_half']}
        for k,f in enumerate(folds,1):
            out=root/f'fold_{k}';sel=json.loads((out/'selection.json').read_text());predictions={}
            for artifact in json.loads((out/'models.json').read_text()):
                i=int(artifact['id'][1:]);path=out/(artifact['id']+'.joblib');assert sha256(path)==artifact['sha256']
                assert not set(artifact['train_ids'])&set(ids[f['test']].tolist())
                predictions[i]=joblib.load(path).predict_proba(fdata[specs[i]['feature']][f['test']])[:,1]
            blend=sum(predictions[i]*w for i,w in enumerate(sel['ensemble_weights']) if w>0)
            variants=dict(ensemble_tuned=(blend,sel['ensemble_threshold']),ensemble_half=(blend,.5),
                single_tuned=(predictions[sel['single_index']],sel['single_threshold']),single_logloss_half=(predictions[sel['loss_single_index']],.5))
            for name,(pp,t) in variants.items():
                outputs[name]+=[dict(record_id=int(ids[j]),fold=k,true_class=int(y[j]),review_score=float(p),threshold=t,predicted_class=int(p>=t)) for j,p in zip(f['test'],pp)]
        for name,rows in outputs.items():
            rows.sort(key=lambda r:r['record_id']);assert len(rows)==len({r['record_id'] for r in rows})==len(ids)
            state['results'][name]=search.metrics(np.array([r['true_class'] for r in rows]),np.array([r['review_score'] for r in rows]),np.array([r['predicted_class'] for r in rows]))
            state['results'][name]['fold_accuracy']=[float(np.mean([r['true_class']==r['predicted_class'] for r in rows if r['fold']==k])) for k in range(1,6)]
            write_csv(root/(name+'_oof_predictions.csv'),rows)
        assert all(sha256(root/p)==digest for p,digest in lock.items())
        write_json(root/'results.json',state['results']);write_json(root/'audit.json',dict(passed=True,additional_inner_fits=360,selection_lock_unchanged=True))
        state.update(status='complete',finished_at=time.time(),message='CatBoost 확장 탐색 완료');publish(root,state)
        html=(ROOT/'search_dashboard.html').read_text(encoding='utf-8').replace('const FROZEN=null;',
            'const FROZEN='+json.dumps(state,ensure_ascii=False).replace('</','<\\/')+';')
        (root/'snapshot.html').write_text(html,encoding='utf-8');print(json.dumps(state['results'],indent=2),flush=True)
    except BaseException as exc:
        state.update(status='failed',message=f'{type(exc).__name__}: {exc}');publish(root,state);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--source',required=True)
    args=parser.parse_args();run(args.output,args.source)
