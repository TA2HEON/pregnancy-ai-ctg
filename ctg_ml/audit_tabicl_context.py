"""Verify serialized TabICL training context contains exactly the allowed development rows."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from tabicl import TabICLClassifier
from evaluate_tabicl_local import load_inputs,disable_network
from ctg.data import write_json,sha256


def audit(root):
    disable_network();torch.set_num_threads(8);root=Path(root)
    data,summary,source,features,provenance=load_inputs();ids=data['record_ids'];lookup={int(r):j for j,r in enumerate(ids)}
    y=(data['y']!=0).astype(int);count=0
    for k,plan in enumerate(source['inner_folds'],1):
        dev=np.array([lookup[r] for r in plan['development_ids']])
        for artifact in json.loads((root/f'fold_{k}/models.json').read_text()):
            path=root/f'fold_{k}'/artifact['path'];assert sha256(path)==artifact['sha256']
            m=TabICLClassifier.load(path,device='cpu');group=artifact['feature']
            encoded=m.X_encoder_.transform(features[group][dev]);expected=m.ensemble_generator_.unique_filter_.transform(encoded)
            np.testing.assert_array_equal(expected,m.ensemble_generator_.X_)
            np.testing.assert_array_equal(m.y_encoder_.transform(y[dev]),m.ensemble_generator_.y_)
            assert m.n_samples_in_==len(dev) and m.n_features_in_==features[group].shape[1]
            count+=1
    result=dict(passed=True,saved_contexts_checked=count,context_features_and_labels_match_development_records=True,test_records_in_context=False)
    write_json(root/'context_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();audit(args.run)
