"""Independently reload selected models and reproduce nested search decisions / OOF."""
import argparse
import csv
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from ctg.data import sha256, write_json
from search_local_models import choose_models, metrics


def audit(root, source=None):
    root=Path(root);source=Path(source) if source else root
    base=json.loads((source/'protocol.json').read_text(encoding='utf-8'))
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    fusion='neural_candidates' in protocol
    extension='extension_candidates' in protocol
    fdata=np.load(source/'features.npz');ids=fdata['record_ids'];y=fdata['y'];lookup={int(r):i for i,r in enumerate(ids)}
    assert len(lookup)==468 and np.bincount(y).tolist()==[190,278]
    specs=base['candidates']+(protocol['neural_candidates'] if fusion else protocol.get('extension_candidates',[]))
    if extension:assert sha256(source/'protocol.json')==protocol['source_protocol_sha256']
    if fusion:
        assert sha256(source/'protocol.json')==protocol['source_protocol_sha256']
        import torch
        from search_fusion_local import FusionCNN,predict
        torch.set_num_threads(4)
        dataset_path=Path(__file__).parent/'artifacts/step2_plurality/dataset.npz'
        assert sha256(dataset_path)==protocol['dataset_sha256']
        d=np.load(dataset_path);np.testing.assert_array_equal(ids,d['record_ids']);x=d['x']
        neural_features={'signal':np.empty((len(ids),0),dtype=np.float32),'fusion26':fdata['no_event26'],'fusion34':fdata['all34']}
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    outputs={name:{} for name in ['ensemble_tuned','single_tuned','ensemble_half','single_logloss_half']}
    refits=0;neural_refits=0;seen=[]
    for k,plan in enumerate(base['inner_folds'],1):
        dev=np.array([lookup[r] for r in plan['development_ids']]);dev_ids=set(ids[dev].tolist())
        test=np.array([lookup[r] for r in base['folds'][k-1]['test']]);test_ids=set(ids[test].tolist())
        assert not dev_ids&test_ids and dev_ids|test_ids==set(ids.tolist());seen+=ids[test].tolist()
        inner_seen=[]
        for split in plan['splits']:
            a,b=set(split['train']),set(split['validation']);assert not a&b and a|b==dev_ids
            inner_seen+=split['validation']
        assert len(inner_seen)==len(dev_ids) and set(inner_seen)==dev_ids
        classical=np.load(source/f'fold_{k}/inner_oof.npz');np.testing.assert_array_equal(classical['record_ids'],ids[dev])
        np.testing.assert_array_equal(classical['y'],y[dev]);matrix=classical['probabilities']
        if fusion:
            neural=np.load(root/f'fold_{k}/neural_inner_oof.npz');np.testing.assert_array_equal(neural['record_ids'],ids[dev])
            np.testing.assert_array_equal(neural['y'],y[dev]);matrix=np.column_stack([matrix,neural['probabilities']])
        if extension:
            extended=np.load(root/f'fold_{k}/inner_oof.npz');np.testing.assert_array_equal(extended['record_ids'],ids[dev])
            np.testing.assert_array_equal(extended['y'],y[dev]);np.testing.assert_array_equal(extended['probabilities'][:,:len(base['candidates'])],matrix)
            matrix=extended['probabilities']
        assert np.isfinite(matrix).all() and matrix.shape==(len(dev),len(specs))
        selection=choose_models(specs,matrix,y[dev]);out=root/f'fold_{k}'
        assert selection==json.loads((out/'selection.json').read_text())
        probabilities={}
        for artifact in json.loads((out/'models.json').read_text()):
            refits+=1;candidate=artifact['id'];assert set(artifact['train_ids'])==dev_ids
            i=artifact['index'] if fusion else int(candidate[1:]);spec=specs[i]
            path=out/(artifact['path'] if fusion else candidate+'.joblib');assert sha256(path)==artifact['sha256']
            if not fusion or i<len(base['candidates']):
                probabilities[i]=joblib.load(path).predict_proba(fdata[spec['feature']][test])[:,1]
            else:
                neural_refits+=1;ff=neural_features[spec['feature']];prep=joblib.load(out/(candidate+'_preprocess.joblib'))
                if prep:ff=prep.transform(ff).astype(np.float32)
                model=FusionCNN(ff.shape[1]);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.to(device)
                probabilities[i]=predict(model,x,ff,test,device)
        blend=sum(probabilities[i]*w for i,w in enumerate(selection['ensemble_weights']) if w>0)
        variants=dict(ensemble_tuned=(blend,selection['ensemble_threshold']),ensemble_half=(blend,.5),
            single_tuned=(probabilities[selection['single_index']],selection['single_threshold']),
            single_logloss_half=(probabilities[selection['loss_single_index']],.5))
        for name,(p,threshold) in variants.items():
            for j,score in zip(test,p):outputs[name][int(ids[j])]=(score,threshold,k)
    assert len(seen)==len(set(seen))==len(ids)
    stored=json.loads((root/'results.json').read_text());max_error=0.
    for name,expected in outputs.items():
        rows=list(csv.DictReader((root/(name+'_oof_predictions.csv')).open(encoding='utf-8-sig')))
        assert len(rows)==len({r['record_id'] for r in rows})==len(ids)
        yy=[];pp=[];pred=[]
        for r in rows:
            rid=int(r['record_id']);score,threshold,k=expected[rid]
            assert int(r['true_class'])==y[lookup[rid]] and int(r['fold'])==k
            assert float(r['threshold'])==threshold and int(r['predicted_class'])==int(score>=threshold)
            np.testing.assert_allclose(score,float(r['review_score']),atol=2e-6,rtol=2e-6)
            max_error=max(max_error,abs(score-float(r['review_score'])))
            yy.append(int(r['true_class']));pp.append(float(r['review_score']));pred.append(int(r['predicted_class']))
        computed=metrics(np.array(yy),np.array(pp),np.array(pred))
        assert all(computed[key]==stored[name][key] for key in computed)
    lock=json.loads((root/'selection_lock.json').read_text())
    assert all(sha256(root/path)==digest for path,digest in lock.items())
    result=dict(passed=True,records=468,test_once=True,all_inner_splits_disjoint=True,
        every_selection_reproduced=True,every_saved_model_reloaded=True,models_reloaded=refits,
        neural_models_reloaded=neural_refits,max_prediction_difference=float(max_error),
        metrics_recomputed=True,selection_lock_unchanged=True)
    write_json(root/'independent_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--source')
    args=parser.parse_args()
    with threadpool_limits(limits=1):audit(args.run,args.source)
