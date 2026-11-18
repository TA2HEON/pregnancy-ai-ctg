"""Offline full-parameter TabICLv2 fine-tuning; fixed five-fold CTG evaluation.

Only logging hooks are overridden; optimization/validation are the official API.
All checkpoints are selected before any outer-test predictions are made.
"""
import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['WANDB_MODE'] = 'disabled'

import numpy as np
import torch
from sklearn.metrics import log_loss
from tabicl import FinetunedTabICLClassifier, TabICLClassifier
from threadpoolctl import threadpool_limits
from ctg.data import sha256, write_json, write_csv
from evaluate_neural_local import publish, validate_folds
from evaluate_tabicl_local import ROOT, SOURCE, PRETRAINED, load_inputs, disable_network, NETWORK_ATTEMPTS, model
from search_local_models import metrics

GROUP = 'no_event26'
MAX_EPOCHS = 30
EXTRA = dict(batch_size=1, n_jobs=8, use_amp=False, use_fa3=False, offload_mode=False, kv_cache=False)


class LocalLogger:
    def __init__(self, owner):
        self.owner = owner

    def setup(self, params):
        pass

    def log_step(self, values, step):
        m = self.owner
        name, p = next(iter(m.model_.named_parameters()))
        row = dict(step=int(step), epoch=int(values['train/epoch']) + 1,
                   loss=float(values['train/loss']), lr_next=float(values['train/lr']),
                   sampled_parameter=name, sampled_gradient_max=float(p.grad.abs().max()) if p.grad is not None else 0.,
                   sampled_parameter_delta=float((p.detach().cpu() - m.anchor).abs().max()))
        assert np.isfinite(row['loss'])
        m.steps.append(row)
        m.persist()

    def log_epoch(self, values, step):
        m = self.owner
        row = m.history[-1]
        row.update(train_loss=float(values['train/mean_loss']), step=int(step))
        m.persist()
        print(f"fold={m.fold_number}/5 epoch={row['epoch']}/{MAX_EPOCHS} "
              f"train_loss={row['train_loss']:.5f} val_logloss={row['log_loss']:.5f} "
              f"selected_epoch={m.selected_epoch}", flush=True)

    def finish(self):
        self.owner.persist()


class LoggedFineTuner(FinetunedTabICLClassifier):
    def _make_experiment_logger(self):
        return LocalLogger(self)

    def _validate_current_model(self, *args, **kwargs):
        result = super()._validate_current_model(*args, **kwargs)
        assert np.isfinite(result.primary), 'Validation failed; do not silently score this fit.'
        epoch = len(self.history)
        if epoch == 0:
            self.anchor = next(iter(self.model_.parameters())).detach().cpu().clone()
            self.best_primary = float(result.primary)
            self.selected_epoch = 0
        elif self._is_best_metric(result.primary, self.best_primary):
            self.best_primary = float(result.primary)
            self.selected_epoch = epoch
        self.history.append(dict(epoch=epoch, primary=float(result.primary),
                                 **{k:float(v) for k,v in result.secondary.items()}))
        self.persist()
        return result

    def persist(self):
        data = dict(fold=self.fold_number, selected_epoch=getattr(self, 'selected_epoch', 0),
                    history=self.history, steps=self.steps)
        write_json(self.local_dir/'history.json', data)
        self.live['histories'][str(self.fold_number)] = data
        self.live['current'] = f'Fold {self.fold_number}/5 · epoch {max(0,len(self.history)-1)}/{MAX_EPOCHS}'
        publish(self.run_root, self.live)


def run(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root/'protocol.json').exists():
        raise FileExistsError('Use a fresh output directory.')
    (root/'runner.py').write_bytes(Path(__file__).read_bytes())
    disable_network()
    torch.set_num_threads(8)
    state = dict(status='preparing', started_at=time.time(), current='데이터 검증',
                 message='PC CPU · 실제 가중치 미세조정 · 외부 연결 차단', histories={}, results={})
    publish(root, state)
    (root/'index.html').write_text((ROOT/'tabicl_finetune_dashboard.html').read_text(encoding='utf-8'), encoding='utf-8')
    try:
        data, ds, source, features, provenance = load_inputs()
        ids = data['record_ids']; y = (data['y'] != 0).astype(int); x = features[GROUP]
        folds = validate_folds(ids, source['folds'])
        lookup = {int(r):j for j,r in enumerate(ids)}
        checkpoint = PRETRAINED/provenance['filename']
        params = dict(epochs=MAX_EPOCHS, learning_rate=1e-5, weight_decay=.01,
            grad_clip=1., amp=False, use_lr_scheduler=True, warmup_proportion=.1,
            n_estimators_finetune=2, n_estimators_validation=8, n_estimators_inference=8,
            max_data_size=10000, finetune_ctx_query_ratio=.2, early_stopping=True,
            patience=8, min_delta=.0001, save_interval=0, model_path=str(checkpoint),
            allow_auto_download=False, device='cpu', eval_metric='log_loss',
            freeze_col=False, freeze_row=False, freeze_icl=False, verbose=False,
            extra_classifier_kwargs=EXTRA, wandb_kwargs=None)
        write_json(root/'protocol.json', dict(dataset_sha256=ds['dataset_sha256'],
            feature_cache_sha256=sha256(SOURCE/'features.npz'), feature=GROUP,
            feature_names=source['feature_names'][GROUP], folds=source['folds'],
            context_plans=source['inner_folds'], checkpoint=provenance, parameters=params,
            code_sha256=sha256(__file__), package_version='2.2.0',
            selection='Fixed 26 features selected by all five prior inner searches. One predeclared configuration. Minimum validation logloss, min_delta=0.0001, patience=8, including pretrained epoch 0. No test-driven tuning.',
            context='Gradients: original train 280/281 only. Validation 94 used only for checkpoint selection. After selection, both pretrained and selected-weight models use identical full development 374/375-record ICL context, original order, seed 7000+fold. Test 93/94 never in context or gradient training.',
            threshold=.5, waveform_interpolation=False, label_changes=False,
            limitations='Exploratory repeated internal evaluation; not an independent clinical validation. CTG expert-pattern labels, not preterm-birth prediction.',
            network='Local CPU only, automatic downloads disabled, outbound sockets blocked, no external logger.'))
        baseline_weights = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
        state['status'] = 'training'; publish(root, state)
        with threadpool_limits(limits=8):
            for k, (fold, plan) in enumerate(zip(folds, source['inner_folds']), 1):
                out = root/f'fold_{k}'; out.mkdir()
                random.seed(7000+k); np.random.seed(7000+k); torch.manual_seed(7000+k)
                tr, va, te = (fold[a] for a in ['train','validation','test'])
                dev = np.array([lookup[int(r)] for r in plan['development_ids']])
                assert set(dev) == set(np.r_[tr,va]) and not set(dev)&set(te)
                ft = LoggedFineTuner(random_state=7000+k, **params)
                ft.history=[]; ft.steps=[]; ft.local_dir=out; ft.fold_number=k; ft.live=state; ft.run_root=root
                began = time.time()
                ft.fit(x[tr], y[tr], X_val=x[va], y_val=y[va], output_dir=out)
                assert len(ft.steps)>1 and any(s['sampled_parameter_delta']>0 for s in ft.steps), 'No verified weight updates.'
                changed = sum(int(torch.count_nonzero(v.cpu()!=baseline_weights[n])) for n,v in ft.model_.state_dict().items())
                assert (changed>0) == (ft.selected_epoch>0)
                compact = out/'selected_weights.ckpt'
                torch.save(dict(config=ft.model_config_, state_dict=ft.model_.state_dict(),
                                selected_epoch=ft.selected_epoch, best_validation_logloss=-ft.best_primary), compact)
                selection = dict(fold=k, train_ids=ids[tr].tolist(), validation_ids=ids[va].tolist(),
                    context_ids=ids[dev].tolist(), selected_epoch=ft.selected_epoch,
                    completed_epochs=len(ft.history)-1, optimizer_steps=len(ft.steps),
                    selected_weight_elements_changed=changed,
                    trainable_parameters=sum(p.numel() for p in ft.model_.parameters() if p.requires_grad),
                    baseline_validation_logloss=ft.history[0]['log_loss'],
                    selected_validation_logloss=-ft.best_primary, seconds=time.time()-began,
                    seed=7000+k, checkpoint_sha256=sha256(compact))
                write_json(out/'selection.json', selection)
                del ft; gc.collect()
                for kind in ['pretrained','finetuned']:
                    m = model(7000+k)
                    if kind=='finetuned': m.set_params(model_path=str(compact))
                    m.fit(x[dev], y[dev])
                    assert m.classes_.tolist()==[0,1]
                    m.save(out/(kind+'.pkl'), save_model_weights=False, save_training_data=True, save_kv_cache=False)
                    del m; gc.collect()
        lock = {str(p.relative_to(root)):sha256(p) for p in root.glob('fold_*/*') if p.suffix in ['.pkl','.json'] or p.name=='selected_weights.ckpt'}
        write_json(root/'selection_lock.json', lock)
        state.update(status='evaluating', current='全 fold 선택 완료 · 미사용 테스트 평가'); publish(root, state)
        ps = {kind:np.full(len(y),np.nan) for kind in ['pretrained','finetuned']}
        fold_ids=np.zeros(len(ids),int)
        with threadpool_limits(limits=8):
            for k,fold in enumerate(folds,1):
                te=fold['test']; fold_ids[te]=k
                for kind in ps:
                    m=TabICLClassifier.load(root/f'fold_{k}'/(kind+'.pkl'),device='cpu')
                    ps[kind][te]=m.predict_proba(x[te])[:,1]
                    del m;gc.collect()
        for kind,p in ps.items():
            assert np.isfinite(p).all()
            result=metrics(y,p,(p>=.5).astype(int));result['log_loss']=float(log_loss(y,p))
            result['fold_accuracy']=[float(np.mean((p[f['test']]>=.5)==y[f['test']])) for f in folds]
            state['results'][kind]=result
            write_csv(root/(kind+'_oof_predictions.csv'),[dict(record_id=int(r),fold=int(fold_ids[j]),true_class=int(y[j]),review_score=float(p[j]),predicted_class=int(p[j]>=.5)) for j,r in enumerate(ids)])
        assert all(sha256(root/p)==digest for p,digest in lock.items()) and not NETWORK_ATTEMPTS
        write_json(root/'results.json',state['results'])
        state.update(status='complete',current='학습 및 평가 완료',finished_at=time.time());publish(root,state)
        freeze_dashboard(root,state)
        print(json.dumps(state['results'],indent=2),flush=True)
    except BaseException as e:
        state.update(status='failed',message=f'{type(e).__name__}: {e}');publish(root,state);raise


def freeze_dashboard(root,state):
    html=(ROOT/'tabicl_finetune_dashboard.html').read_text(encoding='utf-8')
    (root/'snapshot.html').write_text(html.replace('const FROZEN=null;', 'const FROZEN='+json.dumps(state,ensure_ascii=False).replace('</','<\\/')+';'),encoding='utf-8')


def audit(root):
    import csv
    root=Path(root).resolve();disable_network();torch.set_num_threads(8)
    data,ds,source,features,provenance=load_inputs();ids=data['record_ids'];y=(data['y']!=0).astype(int);x=features[GROUP]
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    assert protocol['dataset_sha256']==ds['dataset_sha256'] and protocol['code_sha256']==sha256(root/'runner.py')
    assert protocol['feature_cache_sha256']==sha256(SOURCE/'features.npz')
    assert protocol['folds']==source['folds'] and protocol['checkpoint']==provenance
    lock=json.loads((root/'selection_lock.json').read_text());assert all(sha256(root/p)==v for p,v in lock.items())
    folds=validate_folds(ids,source['folds']);lookup={int(r):j for j,r in enumerate(ids)}
    results=json.loads((root/'results.json').read_text());max_error=0.;reloaded=0
    with threadpool_limits(limits=8):
        for kind in ['pretrained','finetuned']:
            rows=list(csv.DictReader((root/(kind+'_oof_predictions.csv')).open(encoding='utf-8-sig')))
            assert len(rows)==len(ids) and len({r['record_id'] for r in rows})==len(ids)
            by_id={int(r['record_id']):r for r in rows};p=np.full(len(y),np.nan)
            for k,(fold,plan) in enumerate(zip(folds,source['inner_folds']),1):
                out=root/f'fold_{k}';sel=json.loads((out/'selection.json').read_text())
                history=json.loads((out/'history.json').read_text())
                best=history['history'][0]['primary'];chosen=0
                for row in history['history'][1:]:
                    if row['primary']>best+.0001:best=row['primary'];chosen=row['epoch']
                assert chosen==sel['selected_epoch'] and abs(best+sel['selected_validation_logloss'])<1e-12
                assert sel['optimizer_steps']==len(history['steps'])>1
                assert any(s['sampled_parameter_delta']>0 for s in history['steps'])
                tr,va,te=(fold[a] for a in ['train','validation','test'])
                assert sel['train_ids']==ids[tr].tolist() and sel['validation_ids']==ids[va].tolist()
                assert set(sel['context_ids'])==set(ids[np.r_[tr,va]]) and not set(sel['context_ids'])&set(ids[te])
                dev=np.array([lookup[int(r)] for r in plan['development_ids']])
                m=TabICLClassifier.load(out/(kind+'.pkl'),device='cpu')
                assert m.device=='cpu' and m.allow_auto_download is False
                encoded=m.X_encoder_.transform(x[dev])
                encoded=m.ensemble_generator_.unique_filter_.transform(encoded)
                np.testing.assert_allclose(m.ensemble_generator_.X_,encoded,rtol=0,atol=0)
                np.testing.assert_array_equal(m.ensemble_generator_.y_,m.y_encoder_.transform(y[dev]))
                p[te]=m.predict_proba(x[te])[:,1];reloaded+=1
                for j in te:
                    row=by_id[int(ids[j])]
                    assert int(row['true_class'])==y[j] and int(row['fold'])==k
                    assert int(row['predicted_class'])==int(p[j]>=.5)
                    max_error=max(max_error,abs(p[j]-float(row['review_score'])))
                del m;gc.collect()
            assert max_error<1e-7
            recalculated=metrics(y,p,(p>=.5).astype(int))
            for name,value in recalculated.items():assert value==results[kind][name]
            if kind=='pretrained':
                previous=ROOT/'runs/tabiclv2_nested_cpu_20261019/no_event26_oof_predictions.csv'
                if previous.exists():
                    old={int(r['record_id']):float(r['review_score']) for r in csv.DictReader(previous.open(encoding='utf-8-sig'))}
                    np.testing.assert_allclose(p,[old[int(r)] for r in ids],rtol=0,atol=1e-7)
    assert not NETWORK_ATTEMPTS
    result=dict(passed=True,reloaded_models=reloaded,test_records=468,each_test_record_once=True,
        context_verified=True,selection_reproduced=True,real_gradient_updates_verified=True,
        max_prediction_error=max_error,outbound_connection_attempts=len(NETWORK_ATTEMPTS))
    write_json(root/'audit.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args();(audit if args.audit_only else run)(args.output)
