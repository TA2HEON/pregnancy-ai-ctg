"""Fixed waveform-quality routing of already fitted held-out predictors."""
import json
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv,sha256
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent;SOURCE=ROOT/'runs/uc_missing_20261104';OUT=ROOT/'runs/uc_routing_20261104'

def main():
 OUT.mkdir(exist_ok=False)
 protocol=dict(primary='quality_route',methods={'quality_route':'If own UC has >=300second constant valid run, use masked model; otherwise original baseline. Waveform-only gate, no label or ID.', 'protect_unaffected_path':'Use masked model except restore original baseline probability vector when own UC is not flagged AND baseline argmax is pathological. No label or record ID.', 'equal_blend':'Fixed0.5 baseline+0.5 masked probability mean; argmax.'},selection='Rules fixed before computing candidate results. All10 cached matched OOF splits evaluated, no thresholds tuned. Exploratory reuse of CTU and inspected failure cases; not fresh independent validation.',fitting='Reuse50 previously fitted GPU masked contexts plus matched baseline OOF scores. No new fitting for deterministic routing.',source_hashes={str(p):sha256(p) for p in [Path(__file__),SOURCE/'features.npz',SOURCE/'protocol.json',SOURCE/'predictions.csv']})
 write_json(OUT/'protocol.json',protocol)
 a=np.load(SOURCE/'features.npz');ids,y,g=a['record_ids'],a['y'],a['flagged'];names=json.loads((SOURCE/'feature_names.json').read_text(encoding='utf-8'));e=np.load(ROOT/'runs/expert_opinions_20261027/inputs.npz');np.testing.assert_array_equal(ids,e['record_ids'])
 results=[];rows=[];case=[];diff=[];ppall=[]
 for rep in range(1,11):
  c=np.load(SOURCE/f'repeat_{rep:02d}/oof.npz');np.testing.assert_array_equal(ids,c['record_ids']);b,m=c['baseline36'],c['uc_mask36'];bp,mp=b.argmax(1),m.argmax(1)
  pp=dict(baseline36=b,uc_mask36=m,quality_route=np.where(g[:,None],m,b),protect_unaffected_path=np.where(((~g)&(bp==2))[:,None],b,m),equal_blend=(b+m)/2)
  ppall.append(pp);rr={}
  original_removed=(y!=2)&(bp==2)&(mp!=2);original_added=(y!=2)&(bp!=2)&(mp==2)
  for name,p in pp.items():
   pred=p.argmax(1);s=summarize(y,b,p);s['path_fn']=int(sum((y==2)&(pred!=2)));s['retained_fp_removals']=int(sum(original_removed&(pred!=2)));s['previous_fp_removals']=int(original_removed.sum());s['new_fp_vs_mask']=int(sum((y!=2)&(mp!=2)&(pred==2)));s['path_rescued_vs_mask']=int(sum((y==2)&(mp!=2)&(pred==2)));s['path_lost_vs_mask']=int(sum((y==2)&(mp==2)&(pred!=2)));rr[name]=s
   for i,rid in enumerate(ids):rows.append(dict(repeat=rep,record_id=int(rid),label=int(y[i]),flagged=bool(g[i]),method=name,prediction=int(pred[i]),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])))
  for i in np.flatnonzero((y==2)&(bp==2)&(mp!=2)):
   v=e['expert_labels'][i];case.append(dict(repeat=rep,record_id=int(ids[i]),flagged=bool(g[i]),votes=np.bincount(v[v>=0],minlength=3).tolist(),baseline_prob=b[i].tolist(),masked_prob=m[i].tolist(),candidate_predictions={n:int(p[i].argmax()) for n,p in pp.items()}))
  results.append(dict(repeat=rep,methods=rr));np.savez_compressed(OUT/f'repeat_{rep:02d}.npz',record_ids=ids,**pp)
 target=sorted({v['record_id'] for v in case})
 for rid in target:
  i=list(ids).index(rid)
  for j,n in enumerate(names):
   before,after=a['baseline36'][i,j],a['uc_mask36'][i,j]
   diff.append(dict(record_id=rid,feature=n,before=float(before),after=float(after),changed=not bool(np.isclose(before,after,equal_nan=True))))
 keys=['accuracy','path_fn','path_fp','additional_misses','new_path_detected','retained_fp_removals','previous_fp_removals','new_fp_vs_mask','path_rescued_vs_mask','path_lost_vs_mask']
 summary={n:{k:float(np.mean([r['methods'][n][k] for r in results])) for k in keys} for n in pp}
 wins={n:dict(both_lower_than_baseline=sum(r['methods'][n]['path_fn']<r['methods']['baseline36']['path_fn'] and r['methods'][n]['path_fp']<r['methods']['baseline36']['path_fp'] for r in results),lower_fn_no_higher_fp_than_mask=sum(r['methods'][n]['path_fn']<r['methods']['uc_mask36']['path_fn'] and r['methods'][n]['path_fp']<=r['methods']['uc_mask36']['path_fp'] for r in results)) for n in pp}
 write_json(OUT/'results.json',results);write_json(OUT/'summary.json',dict(means=summary,wins=wins));write_json(OUT/'additional_miss_cases.json',case);write_csv(OUT/'case_features.csv',diff);write_csv(OUT/'predictions.csv',rows)
 for p,h in protocol['source_hashes'].items():assert sha256(p)==h
 write_json(OUT/'audit.json',dict(passed=True,records=468,repeats=10,new_fits=0,rules_use_labels=False,source_hashes_unchanged=True))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
