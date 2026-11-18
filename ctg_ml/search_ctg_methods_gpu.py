"""Predeclared nested local GPU methods comparison. No outer-test selection."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['WANDB_MODE']='disabled'
import csv,gc,json,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import xgboost as xgb
from tabicl import TabICLClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score,log_loss,confusion_matrix
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from ctg.data import annotation_votes,sha256,write_json,write_csv
from evaluate_tabicl_local import load_inputs,model,disable_network,NETWORK_ATTEMPTS
from train_threeclass_gpu import score3,Tee
from search_local_models import metrics as binary_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/method_search_gpu_20261026'

def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def normalize(p):
    p=np.clip(np.asarray(p,dtype=float),1e-10,1);return p/p.sum(1,keepdims=True)

def measures(y,p):
    p=normalize(p);yp=p.argmax(1)
    return dict(macro_f1=float(f1_score(y,yp,labels=[0,1,2],average='macro',zero_division=0)),logloss=float(log_loss(y,p,labels=[0,1,2])),accuracy=float(np.mean(yp==y)),path_recall=float(np.mean(yp[y==2]==2)))

def candidates():
    result=[]
    for feature in ['basic18','base26','compact42','full175']:
        for mode in ['hard','path2','path4','balanced','agreement','soft','mixed']:
            for depth in [2,4]:result.append(dict(family='xgb',feature=feature,mode=mode,depth=depth,rounds=250))
        for mode in ['hard','path2','balanced']:result.append(dict(family='catboost',feature=feature,mode=mode,depth=4,rounds=250))
    for feature in ['basic18','base26','compact42']:
        for mode in ['hard','path2','balanced']:result.append(dict(family='tabicl',feature=feature,mode=mode))
    for i,s in enumerate(result):s['id']=f'c{i:03d}'
    return result

def fit(spec,x,y,q,train,seed,path,validation=None):
    start=time.time();xt=x[train];yt=y[train];qt=q[train];weights=np.ones(len(train));ctx=np.arange(len(train))
    if spec['mode']=='path2':weights[yt==2]=2
    if spec['mode']=='path4':weights[yt==2]=4
    if spec['mode']=='balanced':weights=len(yt)/(3*np.bincount(yt,minlength=3)[yt])
    if spec['mode']=='agreement':weights=.5+.5*qt.max(1)
    details=dict(spec=spec,seed=seed,training_rows=len(train))
    if spec['family']=='xgb':
        if spec['mode'] in ['soft','mixed']:
            target=qt if spec['mode']=='soft' else .5*qt+.5*np.eye(3)[yt]
            xt=np.repeat(xt,3,axis=0);yt=np.tile(np.arange(3),len(train));weights=target.reshape(-1);mask=weights>0
            xt=xt[mask];yt=yt[mask];weights=weights[mask]
            assert abs(weights.sum()-len(train))<1e-5
        dm=xgb.DMatrix(xt,label=yt,weight=weights);history={}
        evals=[]
        if validation is not None:evals=[(xgb.DMatrix(x[validation],label=y[validation]),'inner_validation_hard_labels')]
        params=dict(objective='multi:softprob',num_class=3,eval_metric='mlogloss',device='cuda:0',tree_method='hist',max_depth=spec['depth'],eta=.04,min_child_weight=3,reg_lambda=8,subsample=1.,colsample_bytree=.85,seed=seed,nthread=8)
        m=xgb.train(params,dm,num_boost_round=spec['rounds'],evals=evals,evals_result=history,verbose_eval=False)
        config=json.loads(m.save_config());assert config['learner']['generic_param']['device'].startswith('cuda')
        m.save_model(str(path.with_suffix('.ubj')));details.update(device=config['learner']['generic_param']['device'],history=history,expanded_rows=len(yt))
    elif spec['family']=='catboost':
        med=np.nanmedian(xt,axis=0);med=np.nan_to_num(med,nan=0);xt=np.where(np.isfinite(xt),xt,med)
        m=CatBoostClassifier(iterations=spec['rounds'],depth=spec['depth'],learning_rate=.04,l2_leaf_reg=8,loss_function='MultiClass',task_type='GPU',devices='0',thread_count=8,random_seed=seed,verbose=False,allow_writing_files=False)
        ev=None if validation is None else (np.where(np.isfinite(x[validation]),x[validation],med),y[validation])
        m.fit(xt,yt,sample_weight=weights,eval_set=ev,use_best_model=False)
        assert m.get_param('task_type')=='GPU';m.save_model(str(path.with_suffix('.cbm')));np.save(path.with_suffix('.median.npy'),med)
        details.update(device='GPU:0',history=m.get_evals_result());m=(m,med)
    else:
        if spec['mode']=='path2':ctx=np.r_[ctx,np.flatnonzero(yt==2)]
        if spec['mode']=='balanced':
            rng=np.random.default_rng(seed);target=int(np.bincount(yt).max());extra=[]
            for c in range(3):
                cc=np.flatnonzero(yt==c);extra.extend(rng.choice(cc,size=target-len(cc),replace=True).tolist())
            ctx=np.r_[ctx,np.array(extra,dtype=int)]
        m=model(seed);m.set_params(device='cuda:0');m.fit(xt[ctx],yt[ctx]);assert m.classes_.tolist()==[0,1,2]
        m.save(path.with_suffix('.pkl'),save_model_weights=False,save_training_data=True,save_kv_cache=False)
        details.update(device='cuda:0',context_local_indices=ctx.tolist(),context_rows=len(ctx),learning='Frozen pretrained weights; context composition experiment, no gradient update')
    details['seconds']=time.time()-start;write_json(path.with_suffix('.json'),details)
    return m

def predict(spec,m,x):
    if spec['family']=='xgb':p=m.predict(xgb.DMatrix(x))
    elif spec['family']=='catboost':
        mod,med=m;p=mod.predict_proba(np.where(np.isfinite(x),x,med))
    else:p=m.predict_proba(x)
    assert p.shape==(len(x),3) and np.isfinite(p).all();return normalize(p)

def reload(spec,path):
    if spec['family']=='xgb':m=xgb.Booster();m.load_model(str(path.with_suffix('.ubj')));m.set_param({'device':'cuda:0'});return m
    if spec['family']=='catboost':m=CatBoostClassifier();m.load_model(str(path.with_suffix('.cbm')));return m,np.load(path.with_suffix('.median.npy'))
    return TabICLClassifier.load(path.with_suffix('.pkl'),device='cuda:0')

def key(y,p,i):
    z=measures(y,p);return (z['macro_f1'],-z['logloss'],-i)

def choose(specs,p,y,by):
    # Every decision here only uses inner OOF predictions.
    tracks={}
    groups={'xgb_hard':[i for i,s in enumerate(specs) if s['family']=='xgb' and s['mode'] not in ['soft','mixed']],
            'xgb_votes':[i for i,s in enumerate(specs) if s['family']=='xgb' and s['mode'] in ['soft','mixed']],
            'catboost':[i for i,s in enumerate(specs) if s['family']=='catboost'],
            'tabicl':[i for i,s in enumerate(specs) if s['family']=='tabicl'],
            'all_single':list(range(len(specs)))}
    for name,indices in groups.items():
        i=max(indices,key=lambda i:key(y,p[:,i],i));w=np.zeros(len(specs));w[i]=1;tracks[name]=dict(weights=w.tolist(),class_multiplier=[1,1,1],threshold=.5,selected_index=i)
    # Diverse blend: best candidate in each family/objective group; select mixture by inner Macro-F1.
    pool=sorted(set(tracks[n]['selected_index'] for n in ['xgb_hard','xgb_votes','catboost','tabicl']))
    best=None;hist=[];running=np.zeros((len(y),3));chosen=[]
    for step in range(12):
        i=max(pool,key=lambda i:key(y,(running+p[:,i])/(step+1),i));chosen.append(i);running+=p[:,i];avg=running/(step+1);val=key(y,avg,step)
        hist.append(dict(step=step+1,candidate=i,**measures(y,avg)))
        if best is None or val>best[0]:best=(val,list(chosen))
    w=np.bincount(best[1],minlength=len(specs))/len(best[1]);base=np.einsum('nck,c->nk',p,w)
    tracks['ensemble']=dict(weights=w.tolist(),class_multiplier=[1,1,1],threshold=.5,history=hist)
    # Prespecified pathological decision multipliers; a cost-sensitive decision, not probability calibration.
    options=[1.,1.25,1.5,2.,3.];a=max(options,key=lambda a:(key(y,normalize(base*np.array([1,1,a])),0),-a))
    tracks['ensemble_pathology']=dict(weights=w.tolist(),class_multiplier=[1,1,a],threshold=.5)
    # Separate binary-accuracy selection, same fixed candidate pool and inner records (ties excluded).
    ok=by>=0;binary_options=[]
    for name in ['xgb_hard','xgb_votes','catboost','tabicl','all_single','ensemble']:
        ww=np.array(tracks[name]['weights']);pp=np.einsum('nck,c->nk',p,ww)[:,1:].sum(1)
        for threshold in [.35,.4,.45,.5,.55,.6,.65]:
            yy=by[ok];qq=pp[ok];acc=float(np.mean((qq>=threshold)==yy));loss=float(log_loss(yy,qq,labels=[0,1]))
            binary_options.append((acc,-loss,-abs(threshold-.5),name,threshold))
    bestb=max(binary_options,key=lambda r:(r[0],r[1],r[2],r[3]));name=bestb[3]
    tracks['binary_selected']=dict(weights=tracks[name]['weights'],class_multiplier=[1,1,1],threshold=bestb[4],base_track=name,inner_accuracy=bestb[0])
    return tracks

def main():
    assert torch.cuda.is_available();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    disable_network();d,ds,source,cache,prov=load_inputs();ids=d['record_ids'];y=d['y'];lookup={int(r):i for i,r in enumerate(ids)}
    votes=annotation_votes(ROOT.parent/'ExpertAnnCTU-UHB-CTG_20150203.csv','first',2)
    q=np.array([[votes[int(r)].get(c,0) for c in [1,2,3]] for r in ids],dtype=float);q/=q.sum(1,keepdims=True)
    assert np.all(q.argmax(1)==y)
    by=np.array([-1 if votes[int(r)].get(1,0)==sum(votes[int(r)].get(c,0) for c in [2,3]) else int(q[i,1:].sum()>q[i,0]) for i,r in enumerate(ids)])
    assert (by>=0).sum()==466
    evnames=source['feature_names']['events175'];evix=[j for j,n in enumerate(evnames) if n.startswith('event_') or n=='signal_jump_over25_count']
    features={'basic18':cache['basic_stats18'],'base26':cache['no_event26'],'compact42':np.column_stack([cache['no_event26'],cache['events175'][:,evix]]),'full175':cache['events175']}
    assert features['compact42'].shape[1]==42
    specs=candidates();assert len(specs)==77
    plans=[]
    for k,fold in enumerate(source['folds'],1):
        dev=np.array([lookup[r] for r in source['inner_folds'][k-1]['development_ids']]);te=np.array([lookup[r] for r in fold['test']]);assert not set(dev)&set(te) and len(dev)+len(te)==468
        splits=[(dev[a],dev[b]) for a,b in StratifiedKFold(3,shuffle=True,random_state=2600+k).split(dev,y[dev])]
        for tr,va in splits:assert not set(tr)&set(va) and set(tr)|set(va)==set(dev)
        plans.append((dev,te,splits))
    paths=[ROOT/'artifacts/step2_plurality/dataset.npz',ROOT/'runs/broad_nested_local_v1/features.npz',ROOT.parent/'ExpertAnnCTU-UHB-CTG_20150203.csv']
    hashes={str(p):sha256(p) for p in paths}
    protocol=dict(candidates=specs,candidate_count=77,inner_fits=77*3*5,primary='ensemble selected by inner Macro-F1',secondary=['family-selected tracks','pathology decision multiplier','binary-selected track on 466 non-tie records'],selection='All candidate weights/rounds fixed. Three inner folds. Full outer selection lock before outer predictions. No test-driven retuning.',outer_ids=[dict(development=ids[dev].tolist(),test=ids[te].tolist(),inner=[dict(train=ids[tr].tolist(),validation=ids[va].tolist()) for tr,va in splits]) for dev,te,splits in plans],feature_names={'basic18':source['feature_names']['basic_stats18'],'base26':source['feature_names']['no_event26'],'compact42':source['feature_names']['no_event26']+[evnames[j] for j in evix],'full175':evnames},soft_labels='Each training record expanded into up to 3 identical feature rows with class targets and weights equal to expert vote proportions. Total weight=1 per record. Mixed=.5 hard+.5 votes. No validation/test records expanded into training.',weights='path2/path4: hard pathological weight 2/4; balanced inverse training frequency; agreement .5+.5 max vote fraction',tabicl='Pretrained frozen weights; hard/path2/balanced context. Duplicates remain only within training context.',gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=torch.cuda.get_device_name(0),versions=dict(torch=torch.__version__,xgboost=xgb.__version__),source_hashes=hashes,script_sha256=sha256(__file__),limitations='Exploratory repeatedly inspected CTU cohort; no clinical or external validation. Event proxies already implemented, not newly validated clinical detectors. No new patient data.',references=['https://xgboost.readthedocs.io/en/stable/parameter.html','https://proceedings.mlr.press/v216/sucholutsky23a.html'])
    resume='--evaluate-only' in sys.argv
    if not resume:
        write_json(OUT/'protocol.json',protocol);np.savez_compressed(OUT/'inputs.npz',record_ids=ids,y=y,binary_y=by,vote_targets=q,**features)
    else:
        saved=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
        assert saved['candidates']==specs and saved['outer_ids']==protocol['outer_ids'] and saved['source_hashes']==hashes
    count=0;all_selection=[]
    with threadpool_limits(limits=8):
        for k,(dev,te,splits) in enumerate(plans,1):
            if resume:
                all_selection.append(json.loads((OUT/f'fold_{k}'/'selection.json').read_text()))
                count+=3*len(specs)
                continue
            folder=OUT/f'fold_{k}';folder.mkdir();(folder/'inner').mkdir();(folder/'final').mkdir()
            matrix=np.full((len(dev),len(specs),3),np.nan);position={j:i for i,j in enumerate(dev)};score_rows=[]
            for j,spec in enumerate(specs):
                for inner,(tr,va) in enumerate(splits,1):
                    path=folder/'inner'/f"{spec['id']}_i{inner}"
                    m=fit(spec,features[spec['feature']],y,q,tr,3000+k*10+inner,path,validation=va)
                    pp=predict(spec,m,features[spec['feature']][va]);matrix[[position[i] for i in va],j]=pp
                    del m;gc.collect();torch.cuda.empty_cache();count+=1
                    write_json(OUT/'status.json',dict(status='inner_search',fold=k,candidate=j+1,candidates=77,completed_fits=count,total_inner_fits=1155,current=spec))
                row=dict(**spec,**measures(y[dev],matrix[:,j]));score_rows.append(row)
                if (j+1)%5==0 or j==76:print(f'fold={k}/5 candidates={j+1}/77 fits={count}/1155',flush=True)
            assert np.isfinite(matrix).all();np.savez_compressed(folder/'inner_oof.npz',record_ids=ids[dev],y=y[dev],binary_y=by[dev],probabilities=matrix)
            write_csv(folder/'inner_scores.csv',[{**{key:s.get(key,'') for key in ['id','family','feature','mode','depth','rounds']},**{key:s[key] for key in ['macro_f1','logloss','accuracy','path_recall']}} for s in score_rows])
            selection=choose(specs,matrix,y[dev],by[dev]);all_selection.append(selection);write_json(folder/'selection.json',selection)
            used=sorted(set(i for s in selection.values() for i,w in enumerate(s['weights']) if w>0))
            for i in used:
                s=specs[i];m=fit(s,features[s['feature']],y,q,dev,4000+k,folder/'final'/s['id']);del m;gc.collect();torch.cuda.empty_cache()
            write_json(folder/'final_manifest.json',dict(indices=used,train_ids=ids[dev].tolist(),test_ids=ids[te].tolist()))
    if resume:
        lock=json.loads((OUT/'selection_lock.json').read_text());assert all(sha256(OUT/p)==h for p,h in lock.items())
    else:
        lock={str(p.relative_to(OUT)):sha256(p) for p in OUT.glob('fold_*/final/*')}
        lock.update({str(p.relative_to(OUT)):sha256(p) for p in OUT.glob('fold_*/selection.json')});write_json(OUT/'selection_lock.json',lock)
    tracknames=list(all_selection[0]);preds={n:np.full((468,3),np.nan) for n in tracknames};thresholds={n:np.full(468,.5) for n in tracknames};audit_delta=0.;reloaded=0
    with threadpool_limits(limits=8):
        for k,(dev,te,splits) in enumerate(plans,1):
            folder=OUT/f'fold_{k}';selection=all_selection[k-1];used=json.loads((folder/'final_manifest.json').read_text())['indices'];p=np.zeros((len(te),len(specs),3))
            for i in used:
                spec=specs[i];path=folder/'final'/spec['id'];m=reload(spec,path);p[:,i]=predict(spec,m,features[spec['feature']][te]);del m;gc.collect();torch.cuda.empty_cache()
                m=reload(spec,path);again=predict(spec,m,features[spec['feature']][te]);audit_delta=max(audit_delta,float(abs(again-p[:,i]).max()));del m;gc.collect();torch.cuda.empty_cache();reloaded+=1
            for name,s in selection.items():
                pp=np.einsum('nck,c->nk',p,np.array(s['weights']));preds[name][te]=normalize(pp*np.array(s['class_multiplier']));thresholds[name][te]=s['threshold']
            print(f'outer evaluation {k}/5 complete',flush=True)
    results={};eligible=by>=0
    for name,p in preds.items():
        assert np.isfinite(p).all();qbin=p[:,1:].sum(1);results[name]=dict(three_class=score3(y,p),binary=binary_metrics(by[eligible],qbin[eligible],qbin[eligible]>=thresholds[name][eligible]))
        write_csv(OUT/f'{name}_predictions.csv',[dict(record_id=int(r),true_class=int(y[i]),predicted_class=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2]),binary_y=int(by[i]),binary_score=float(qbin[i]),binary_threshold=float(thresholds[name][i])) for i,r in enumerate(ids)])
    # Selection replay from persisted inner predictions, without consulting outer outcomes.
    for k in range(1,6):
        a=np.load(OUT/f'fold_{k}'/'inner_oof.npz');again=choose(specs,a['probabilities'],a['y'],a['binary_y']);assert again==all_selection[k-1]
    assert audit_delta<1e-6 and not NETWORK_ATTEMPTS and all(sha256(p)==h for p,h in hashes.items()) and all(sha256(OUT/p)==h for p,h in lock.items())
    write_json(OUT/'results.json',results);write_json(OUT/'audit.json',dict(passed=True,inner_fits=count,selected_models_reloaded=reloaded,max_reload_difference=audit_delta,selection_replayed=True,outer_predictions_after_lock=True,sources_unchanged=True,network_attempts=0))
    write_json(OUT/'status.json',dict(status='complete',inner_fits=count,results=results))
    report(results,all_selection,specs)
    print(json.dumps(results,indent=2),flush=True)

def report(results,selections,specs):
    labels={'xgb_hard':'GPU XGBoost / 가중치 탐색','xgb_votes':'GPU XGBoost / 투표 비율','catboost':'GPU CatBoost','tabicl':'TabICL / 문맥·특징 탐색','all_single':'내부 검증 선택 단일 모델','ensemble':'내부 검증 선택 앙상블 [주 평가]','ensemble_pathology':'앙상블 + 병적 판정 가중치','binary_selected':'이진 목표 별도 선택 [보조 평가]'}
    table=''.join(f"<tr><td>{labels[n]}</td><td>{r['three_class']['accuracy']:.2%}</td><td>{r['three_class']['macro_f1']:.3f}</td><td>{r['three_class']['recall'][2]:.2%}</td><td>{r['three_class']['precision'][2]:.2%}</td><td>{r['binary']['accuracy']:.2%}</td><td>{r['binary']['confusion_matrix'][0][1]}</td><td>{r['binary']['confusion_matrix'][1][0]}</td></tr>" for n,r in results.items())
    choices=[]
    for k,selection in enumerate(selections,1):
        for name,s in selection.items():
            for i,w in enumerate(s['weights']):
                if w>0:choices.append(dict(fold=k,track=name,weight=w,**specs[i],threshold=s['threshold'],pathology_multiplier=s['class_multiplier'][2]))
    keys=['fold','track','weight','id','family','feature','mode','depth','rounds','threshold','pathology_multiplier'];write_csv(OUT/'selected_methods.csv',[{k:r.get(k,'') for k in keys} for r in choices])
    doc=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>CTG 로컬 GPU 방법론 비교</title><style>body{{max-width:1250px;margin:30px auto;padding:20px;font:15px/1.7 'Malgun Gothic',sans-serif;color:#20354b}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}table{{border-collapse:collapse;width:100%}}section{{margin:25px 0}}a{{color:#006d88}}</style><h1>CTG 로컬 GPU 방법론 비교</h1><p>77개 후보 × 내부 3분할 × 외부 5분할 = 1,155회 학습/문맥 구성. GPU XGBoost 56개, GPU CatBoost 12개, GPU TabICL 문맥 구성 9개. 기존 468건의 3분류 라벨과 외부 분할 유지. 이진 지표는 동률 제외 466건의 이진 다수결 정답.</p><table><tr><th>방법</th><th>3분류 정확도</th><th>Macro-F1</th><th>병적 재현율</th><th>병적 정밀도</th><th>이진 정확도</th><th>정상 오탐</th><th>확인 필요 누락</th></tr>{table}</table><section><h2>실험 범위</h2><p>18개 기본 통계, 기존 26개, 26개+이벤트/회복 16개로 구성한 42개, 기존 전체 시간 특징 175개를 비교했습니다. 이벤트는 연구용 대용 특징이며 임상 검출기로 검증되지 않았습니다. 가중치는 병적 2·4배, 클래스 균형, 완만한 합의도 가중치를 포함했습니다.</p><p>투표 비율 실험은 학습 기록의 특징을 클래스별로 반복하고 가중치를 해당 전문가 투표 비율로 지정해 기대 교차엔트로피 목적을 구현했습니다. 반복된 행은 동일 학습 기록에 속하며 독립 환자 수가 늘어난 것이 아닙니다. hard와 50% 혼합도 비교했습니다. TabICL은 사전학습 가중치를 고정하고 문맥만 변경했으므로 모든 후보가 신경망 재학습은 아닙니다.</p></section><section><h2>선택과 검증</h2><p>후보·분할·선택 규칙을 먼저 저장했습니다. 각 외부 학습 집합에서 내부 3분할 예측으로 모델과 앙상블을 선택했고, 모든 외부 모델을 고정한 뒤 테스트를 계산했습니다. 주 평가는 Macro-F1로 선택한 앙상블입니다. 이진 목표 별도 선택은 내부 이진 정확도로 방법과 0.35~0.65 임계값을 선택한 보조 분석입니다. 병적 판정 가중치는 의사결정 조정이며 확률 보정이 아닙니다.</p><p>저장 모델 재로딩, 내부 선택 재현, 입력/라벨 원본 해시 불변, 분할 분리 검사를 완료했습니다. 이미 반복 관찰한 코호트라 최종 일반화 성능은 별도 환자 데이터로 확인해야 합니다. 여러 결과 중 가장 높은 외부 점수를 독립 검증된 최적 방법이라고 부르지 않습니다.</p></section><p><a href="selected_methods.csv">분할별 선택 방법</a> · <a href="results.json">전체 수치</a> · <a href="protocol.json">사전 정의 규칙</a> · <a href="audit.json">검증 결과</a> · <a href="console.log">진행 로그</a></p></html>'''
    (OUT/'REPORT.html').write_text(doc,encoding='utf-8')

if __name__=='__main__':
    resume='--evaluate-only' in sys.argv
    if resume:
        assert (OUT/'selection_lock.json').exists();(OUT/'evaluation_runner.py').write_bytes(Path(__file__).read_bytes())
    else:
        OUT.mkdir(parents=True,exist_ok=False);(OUT/'runner.py').write_bytes(Path(__file__).read_bytes())
    with (OUT/'console.log').open('a' if resume else 'w',encoding='utf-8') as log:
        stdout,stderr=sys.stdout,sys.stderr;sys.stdout=Tee(stdout,log);sys.stderr=Tee(stderr,log)
        try:main()
        except BaseException as e:
            write_json(OUT/'status.json',dict(status='failed',error=f'{type(e).__name__}: {e}'));traceback.print_exc();sys.exit(1)
        finally:sys.stdout,sys.stderr=stdout,stderr
