"""Controlled fixed-feature comparison declared before outer search results."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import sys,json,gc
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from search_ctg_methods_gpu import fit,predict,reload,normalize
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from ctg.data import write_json,write_csv,sha256
from train_threeclass_gpu import score3
from search_local_models import metrics
ROOT=Path(__file__).resolve().parent
SEARCH=ROOT/'runs/method_search_gpu_20261026'
OUT=ROOT/'runs/fixed_features_gpu_20261026'
def main():
    if '--prepare' in sys.argv:
        assert not (SEARCH/'results.json').exists(),'Must declare before seeing outer results'
        OUT.mkdir(exist_ok=False)
        write_json(OUT/'protocol.json',dict(features=['basic18','base26','compact42'],model='Frozen pretrained TabICLv2',seed='4000+fold',context='Same full outer development IDs/order; hard 3-class labels; no duplication',selection='None; all three predeclared fixed alternatives reported',rationale='compact42 repeatedly selected in first three inner validations; outer predictions not yet available',search_protocol_sha256=sha256(SEARCH/'protocol.json'),script_sha256=sha256(__file__)))
        print('Declared three fixed-feature comparisons before outer results.');return
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    protocol=json.loads((OUT/'protocol.json').read_text());source=json.loads((SEARCH/'protocol.json').read_text(encoding='utf-8'));a=np.load(SEARCH/'inputs.npz');ids=a['record_ids'];y=a['y'];by=a['binary_y'];q=a['vote_targets'];lookup={int(r):i for i,r in enumerate(ids)}
    ps={name:np.full((468,3),np.nan) for name in protocol['features']};delta=0
    with threadpool_limits(limits=8):
        for k,plan in enumerate(source['outer_ids'],1):
            dev=np.array([lookup[r] for r in plan['development']]);te=np.array([lookup[r] for r in plan['test']]);assert not set(dev)&set(te)
            folder=OUT/f'fold_{k}';folder.mkdir()
            for name in ps:
                spec=dict(family='tabicl',feature=name,mode='hard',id=name)
                m=fit(spec,a[name],y,q,dev,4000+k,folder/name);ps[name][te]=predict(spec,m,a[name][te]);del m;gc.collect();torch.cuda.empty_cache()
                m=reload(spec,folder/name);pp=predict(spec,m,a[name][te]);delta=max(delta,float(abs(pp-ps[name][te]).max()));del m;gc.collect();torch.cuda.empty_cache()
            print(f'Fixed feature comparison fold {k}/5 complete',flush=True)
    results={};eligible=by>=0
    for name,p in ps.items():
        assert np.isfinite(p).all();bb=p[:,1:].sum(1)
        results[name]=dict(three_class=score3(y,p),binary=metrics(by[eligible],bb[eligible],bb[eligible]>=.5))
        write_csv(OUT/f'{name}_predictions.csv',[dict(record_id=int(r),true_class=int(y[i]),predicted_class=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])) for i,r in enumerate(ids)])
    assert delta<1e-6 and not NETWORK_ATTEMPTS
    write_json(OUT/'results.json',results);write_json(OUT/'audit.json',dict(passed=True,maximum_reload_difference=delta,same_context_same_seed_same_labels=True,outer_results_not_used_for_selection=True))
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
