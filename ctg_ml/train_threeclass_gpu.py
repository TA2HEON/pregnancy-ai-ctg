"""Local CUDA three-class TabICLv2 CV, with saved training and reload audit."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['WANDB_MODE']='disabled'
import csv,gc,json,random,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,precision_recall_fscore_support,log_loss
from tabicl import TabICLClassifier
from threadpoolctl import threadpool_limits
from finetune_tabicl_local import LoggedFineTuner,LocalLogger
from evaluate_tabicl_local import load_inputs,disable_network,NETWORK_ATTEMPTS,model,PRETRAINED
from evaluate_neural_local import validate_folds,publish
from ctg.data import sha256,write_json,write_csv
from search_local_models import metrics as binary_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs'/os.environ.get('CTG_RUN_NAME','tabiclv2_threeclass_gpu_20261026')
DEVICE='cuda:0'

class GPULogger(LocalLogger):
    def log_step(self,values,step):
        p=next(self.owner.model_.parameters())
        assert p.is_cuda and p.grad is not None and p.grad.is_cuda,'GPU gradients required'
        super().log_step(values,step)
        self.owner.steps[-1].update(parameter_device=str(p.device),gradient_device=str(p.grad.device),gpu_allocated_bytes=torch.cuda.memory_allocated(),gpu_peak_bytes=torch.cuda.max_memory_allocated())
        self.owner.persist()

class GPUFineTuner(LoggedFineTuner):
    def _make_experiment_logger(self):return GPULogger(self)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def score3(y,p):
    yp=p.argmax(axis=1);pr,re,f,s=precision_recall_fscore_support(y,yp,labels=[0,1,2],zero_division=0)
    return dict(n=len(y),correct=int(sum(y==yp)),accuracy=float(accuracy_score(y,yp)),macro_f1=float(f1_score(y,yp,average='macro')),log_loss=float(log_loss(y,p,labels=[0,1,2])),confusion_matrix=confusion_matrix(y,yp,labels=[0,1,2]).tolist(),precision=pr.tolist(),recall=re.tolist(),f1=f.tolist(),support=s.tolist())

def main():
    assert torch.cuda.is_available(),'CUDA unavailable; no CPU fallback'
    torch.cuda.set_device(0);torch.set_num_threads(8)
    # Standard CUDA math attention avoids optional FlashAttention/Windows kernels.
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    disable_network()
    state=dict(status='preparing',started_at=time.time(),current='GPU 3-class',message='Local CUDA, no network',histories={},results={})
    publish(OUT,state)
    try:
        d,ds,source,features,provenance=load_inputs();ids=d['record_ids'];y=d['y'];x=features['no_event26']
        assert np.bincount(y).tolist()==[190,216,62]
        folds=validate_folds(ids,source['folds']);lookup={int(r):i for i,r in enumerate(ids)}
        assignments={int(r['record_id']):int(r['outer_test_fold']) for r in read(ROOT/'runs/cv5_fixed_seed42/oof_assignment.csv')}
        for k,f in enumerate(folds,1):assert all(assignments[int(ids[j])]==k for j in f['test'])
        oldprotocol=json.loads((ROOT/'runs/tabiclv2_finetune_cpu_20261019/protocol.json').read_text(encoding='utf-8'))
        params=oldprotocol['parameters'];params['device']=DEVICE
        params['save_interval']=1
        baseline=PRETRAINED/provenance['filename']
        params['model_path']=str(baseline)
        sourcepaths=[ROOT/'artifacts/step2_plurality/dataset.npz',ROOT/'runs/broad_nested_local_v1/features.npz',baseline,ROOT/'runs/tabiclv2_binary_majority_20261021/finetuned_oof_predictions.csv']
        hashes={str(p):sha256(p) for p in sourcepaths}
        environment=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),device=DEVICE,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),device_count=torch.cuda.device_count(),attention='PyTorch math SDPA on CUDA',amp=False)
        write_json(OUT/'environment.json',environment)
        write_json(OUT/'protocol.json',dict(classes=['normal','suspicious','pathological'],n=468,class_counts=[190,216,62],label_policy='Unchanged original step2 3-class plurality labels; same 468 records',features=source['feature_names']['no_event26'],folds=source['folds'],context_plans=source['inner_folds'],parameters=params,environment=environment,source_hashes=hashes,code_sha256=sha256(__file__),selection='Minimum internal validation logloss, min_delta .0001, patience 8, epoch0 eligible; all folds locked before test prediction',primary='Three-class argmax OOF',secondary='p_suspicious+p_pathological >= .5 on same 466 binary-majority records; no threshold tuning',limitations='Repeated internal cohort; binary comparison retains two ties in 3-class training and changes label/task/device. Earlier CNN/XGBoost used fewer training/context records and different features. Not isolated architecture effects.',network='Offline; outbound connections blocked; no CPU training fallback'))
        baseline_weights=torch.load(baseline,map_location='cpu',weights_only=False)['state_dict']
        print(json.dumps(environment),flush=True)
        state['status']='training'
        with threadpool_limits(limits=8):
            for k,(fold,plan) in enumerate(zip(folds,source['inner_folds']),1):
                folder=OUT/f'fold_{k}';folder.mkdir();random.seed(7000+k);np.random.seed(7000+k);torch.manual_seed(7000+k);torch.cuda.manual_seed_all(7000+k)
                tr,va,te=(fold[s] for s in ['train','validation','test']);dev=np.array([lookup[int(r)] for r in plan['development_ids']])
                assert set(dev)==set(np.r_[tr,va]) and not set(dev)&set(te)
                ft=GPUFineTuner(random_state=7000+k,**params)
                ft.history=[];ft.steps=[];ft.local_dir=folder;ft.fold_number=k;ft.live=state;ft.run_root=OUT
                torch.cuda.reset_peak_memory_stats();began=time.time()
                ft.fit(x[tr],y[tr],X_val=x[va],y_val=y[va],output_dir=folder)
                assert len(ft.steps)>1 and any(s['sampled_parameter_delta']>0 for s in ft.steps)
                assert all(s['gradient_device'].startswith('cuda') for s in ft.steps)
                changed=sum(int(torch.count_nonzero(v.detach().cpu()!=baseline_weights[n])) for n,v in ft.model_.state_dict().items())
                assert (changed>0)==(ft.selected_epoch>0)
                checkpoint=folder/'selected_weights.ckpt'
                torch.save(dict(config=ft.model_config_,state_dict={n:v.detach().cpu() for n,v in ft.model_.state_dict().items()},selected_epoch=ft.selected_epoch),checkpoint)
                write_json(folder/'selection.json',dict(fold=k,train_ids=ids[tr].tolist(),validation_ids=ids[va].tolist(),test_ids=ids[te].tolist(),context_ids=ids[dev].tolist(),selected_epoch=ft.selected_epoch,optimizer_steps=len(ft.steps),changed_weight_elements=changed,seconds=time.time()-began,gpu_peak_bytes=torch.cuda.max_memory_allocated(),checkpoint_sha256=sha256(checkpoint)))
                print(f'GPU fold {k} saved; selected epoch {ft.selected_epoch}; peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB',flush=True)
                del ft;gc.collect();torch.cuda.empty_cache()
                for kind in ['pretrained','finetuned']:
                    m=model(7000+k);m.set_params(device=DEVICE)
                    if kind=='finetuned':m.set_params(model_path=str(checkpoint))
                    m.fit(x[dev],y[dev]);assert m.classes_.tolist()==[0,1,2]
                    m.save(folder/f'{kind}.pkl',save_model_weights=False,save_training_data=True,save_kv_cache=False)
                    del m;gc.collect();torch.cuda.empty_cache()
        lock={str(p.relative_to(OUT)):sha256(p) for p in OUT.glob('fold_*/*') if p.suffix in ['.pkl','.ckpt','.json']}
        write_json(OUT/'selection_lock.json',lock)
        ps={kind:np.full((468,3),np.nan) for kind in ['pretrained','finetuned']};foldids=np.zeros(468,int)
        state['status']='evaluating';publish(OUT,state)
        with threadpool_limits(limits=8):
            for k,fold in enumerate(folds,1):
                te=fold['test'];foldids[te]=k
                for kind in ps:
                    m=TabICLClassifier.load(OUT/f'fold_{k}'/f'{kind}.pkl',device=DEVICE)
                    assert m.classes_.tolist()==[0,1,2]
                    ps[kind][te]=m.predict_proba(x[te]);del m;gc.collect();torch.cuda.empty_cache()
        results={}
        for kind,p in ps.items():
            assert np.isfinite(p).all();np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
            results[kind]=score3(y,p)
            write_csv(OUT/f'{kind}_oof_predictions.csv',[dict(record_id=int(r),fold=int(foldids[i]),true_class=int(y[i]),predicted_class=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])) for i,r in enumerate(ids)])
        write_json(OUT/'results.json',results)
        # Independent reload, context label check and checkpoint selection replay.
        state['status']='auditing';publish(OUT,state);maximum=0.
        with threadpool_limits(limits=8):
            for k,fold in enumerate(folds,1):
                folder=OUT/f'fold_{k}';sel=json.loads((folder/'selection.json').read_text());history=json.loads((folder/'history.json').read_text())
                best=history['history'][0]['primary'];chosen=0
                for h in history['history'][1:]:
                    if h['primary']>best+.0001:best=h['primary'];chosen=h['epoch']
                assert chosen==sel['selected_epoch']
                dev=np.array([lookup[r] for r in sel['context_ids']]);te=fold['test']
                for kind in ps:
                    m=TabICLClassifier.load(folder/f'{kind}.pkl',device=DEVICE)
                    encoded=m.ensemble_generator_.unique_filter_.transform(m.X_encoder_.transform(x[dev]))
                    np.testing.assert_array_equal(encoded,m.ensemble_generator_.X_)
                    np.testing.assert_array_equal(m.y_encoder_.transform(y[dev]),m.ensemble_generator_.y_)
                    pp=m.predict_proba(x[te]);maximum=max(maximum,float(np.max(abs(pp-ps[kind][te]))))
                    del m;gc.collect();torch.cuda.empty_cache()
        assert maximum<1e-6
        previous={}
        classnames=['normal','suspicious','pathological']
        for name in ['cnn','xgboost']:
            rows={int(r['record_id']):r for r in read(ROOT/f'runs/cv5_fixed_seed42/{name}_oof_predictions.csv')}
            assert set(rows)==set(map(int,ids))
            assert [classnames.index(rows[int(r)]['true_class']) for r in ids]==y.tolist()
            pp=np.array([[float(rows[int(r)][f'p_{c}']) for c in classnames] for r in ids]);previous[name]=score3(y,pp)
        binaryrows=read(ROOT/'runs/tabiclv2_binary_majority_20261021/finetuned_oof_predictions.csv')
        bi=np.array([lookup[int(r['record_id'])] for r in binaryrows]);by=np.array([int(r['true_class']) for r in binaryrows]);bp=np.array([float(r['review_score']) for r in binaryrows])
        assert all(int(r['fold'])==foldids[j] for r,j in zip(binaryrows,bi))
        merged=ps['finetuned'][bi,1:].sum(axis=1)
        comparison=dict(three_class_baselines=previous,three_class_tabicl=results,binary_direct=binary_metrics(by,bp,bp>=.5),binary_merged_threeclass=binary_metrics(by,merged,merged>=.5),newly_correct=int(sum(((bp>=.5)!=by)&((merged>=.5)==by))),newly_wrong=int(sum(((bp>=.5)==by)&((merged>=.5)!=by))))
        write_json(OUT/'comparison.json',comparison)
        write_csv(OUT/'binary_comparison466.csv',[dict(record_id=int(ids[j]),true_binary=int(by[i]),direct_binary_score=float(bp[i]),merged_threeclass_score=float(merged[i])) for i,j in enumerate(bi)])
        assert all(sha256(p)==h for p,h in hashes.items()) and all(sha256(OUT/p)==h for p,h in lock.items()) and not NETWORK_ATTEMPTS
        write_json(OUT/'audit.json',dict(passed=True,models_reloaded=10,max_prediction_delta=maximum,classes_and_context_verified=True,selection_reproduced=True,all_optimizer_steps_on_cuda=True,original_sources_unchanged=True,locked_files_unchanged=True,outbound_connections=0))
        render(results,comparison)
        state.update(status='complete',current='GPU 3-class training and audit complete',results=results,finished_at=time.time());publish(OUT,state)
        print(json.dumps(comparison,indent=2),flush=True)
    except BaseException as e:
        state.update(status='failed',message=f'{type(e).__name__}: {e}');publish(OUT,state);raise

def render(results,comparison):
    os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for k,ax in enumerate(axes.flat[:5],1):
        folder=OUT/f'fold_{k}';h=json.loads((folder/'history.json').read_text());sel=json.loads((folder/'selection.json').read_text())
        ax.plot([r['epoch'] for r in h['history']],[r['log_loss'] for r in h['history']],label='검증 logloss')
        ax.plot([r['epoch'] for r in h['history'][1:]],[r['train_loss'] for r in h['history'][1:]],label='학습 loss')
        ax.axvline(sel['selected_epoch'],color='#b07827',ls='--');ax.set(title=f"분할 {k} · 선택 {sel['selected_epoch']} epoch",xlabel='Epoch');ax.legend(fontsize=8)
    axes.flat[-1].axis('off');axes.flat[-1].text(.05,.9,'RTX A5000 / CUDA:0\n3분류 전체 가중치 미세조정\n점선: 검증으로 선택한 epoch\n학습·검증 loss의 대상은 다름',va='top')
    fig.savefig(OUT/'learning_curves.png',dpi=130);plt.close(fig)
    rr=[('기존 CNN',comparison['three_class_baselines']['cnn']),('기존 XGBoost',comparison['three_class_baselines']['xgboost']),('TabICLv2 사전학습',results['pretrained']),('TabICLv2 GPU 미세조정',results['finetuned'])]
    table=''.join(f"<tr><td>{name}</td><td>{r['correct']}/{r['n']}</td><td>{r['accuracy']:.2%}</td><td>{r['macro_f1']:.3f}</td><td>{r['recall'][2]:.2%}</td></tr>" for name,r in rr)
    cm=results['finetuned']['confusion_matrix'];matrix=''.join('<tr><td>'+name+'</td>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for name,row in zip(['정상','의심','병적'],cm))
    btable=''.join(f"<tr><td>{name}</td><td>{r['correct']}/{r['n']}</td><td>{r['accuracy']:.2%}</td><td>{r['review_recall']:.2%}</td><td>{r['normal_fpr']:.2%}</td></tr>" for name,r in [('직접 이진 학습',comparison['binary_direct']),('3분류 확률 합산',comparison['binary_merged_threeclass'])])
    doc=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>GPU 3분류 학습 결과</title><style>body{{max-width:1100px;margin:30px auto;padding:20px;font:16px/1.7 'Malgun Gothic',sans-serif;color:#20354b}}table{{border-collapse:collapse;width:100%}}th,td{{padding:11px;border-bottom:1px solid #ddd;text-align:left}}img{{width:100%}}section{{margin:30px 0}}a{{color:#006a87}}</style><h1>TabICLv2 · 로컬 GPU 3분류 학습</h1><p>정상 190 / 의심 216 / 병적 62 · 기존 468건과 5분할 유지 · RTX A5000 CUDA:0</p><section><h2>3분류 성능</h2><table><tr><th>모델</th><th>정답 수</th><th>정확도</th><th>Macro-F1</th><th>병적 재현율</th></tr>{table}</table><p>이전 모델의 저장 예측을 같은 468건에서 재계산했습니다. 테스트 분할은 같지만 특징·학습/문맥 크기·장치가 달라 모델 종류만의 효과를 분리한 비교는 아닙니다.</p></section><section><h2>GPU 미세조정 혼동행렬</h2><p>행: 전문가 정답, 열: 모델 예측</p><table><tr><th></th><th>정상</th><th>의심</th><th>병적</th></tr>{matrix}</table></section><section><h2>같은 466건·이진 다수결 정답에서 비교</h2><table><tr><th>방법</th><th>정답 수</th><th>정확도</th><th>확인 필요 재현율</th><th>정상 오탐률</th></tr>{btable}</table><p>의심 확률+병적 확률 ≥0.5를 확인 필요로 평가했습니다. 3분류 argmax 후 합치는 방식과 다릅니다. 직접 이진 모델 대비 새로 맞힌 기록 {comparison['newly_correct']}건, 새로 틀린 기록 {comparison['newly_wrong']}건. 3분류 학습에는 원래 468건을 사용해, 직접 이진 학습에서 제외한 동률 2건이 학습·검증 문맥에 있을 수 있습니다.</p></section><section><h2>학습 내용 저장</h2><img src="learning_curves.png"><p>분할별 history.json: epoch별 손실·검증 지표·실제 CUDA 파라미터/gradient 장치·가중치 변화·GPU 메모리. selected_weights.ckpt: 검증으로 선택된 가중치. finetuned.pkl: 해당 가중치와 연결된 학습 문맥. selection.json: 학습/검증/테스트 ID와 선택 시점. 학습 라이브러리의 epoch 체크포인트도 저장했습니다.</p><p>모든 분할의 선택 파일을 고정한 뒤 테스트를 평가했고, 10개 모델을 재로딩해 문맥과 예측을 검증했습니다. epoch 0도 선택 가능하므로 각 분할에서 미세조정이 검증 성능을 개선하지 않으면 사전학습 가중치를 선택합니다.</p></section><p>반복 관찰한 내부 코호트 결과이며 독립 병원 검증 성능이 아닙니다. 이번 결과로 기존 병원 파일의 판정을 갱신하지 않았습니다.</p><p><a href="results.json">3분류 지표</a> · <a href="comparison.json">비교 수치</a> · <a href="finetuned_oof_predictions.csv">468건 예측</a> · <a href="binary_comparison466.csv">이진 비교</a> · <a href="protocol.json">학습 설정</a> · <a href="audit.json">검증</a> · <a href="console.log">학습 로그</a></p></html>'''
    (OUT/'REPORT.html').write_text(doc,encoding='utf-8')

class Tee:
    def __init__(self,original,log):self.original=original;self.log=log
    def write(self,s):self.original.write(s);self.log.write(s);self.log.flush()
    def flush(self):self.original.flush();self.log.flush()

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'runner.py').write_bytes(Path(__file__).read_bytes())
    with (OUT/'console.log').open('w',encoding='utf-8') as log:
        original_stdout,original_stderr=sys.stdout,sys.stderr
        sys.stdout=Tee(original_stdout,log);sys.stderr=Tee(original_stderr,log)
        try:main()
        except BaseException:traceback.print_exc();sys.exit(1)
        finally:sys.stdout,sys.stderr=original_stdout,original_stderr
