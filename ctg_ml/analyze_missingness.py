"""Descriptive missingness audit; no model fitting or threshold tuning."""
from pathlib import Path
import csv
import zipfile
import numpy as np
from ctg.data import load_config,load_dataset,read_record,step2_bounds,write_json,write_csv
from ctg.features import runs

root=Path(__file__).resolve().parent
c=load_config(root/'config.json');d,summary=load_dataset(c)
out=root/'reports/missingness_audit';out.mkdir(parents=True,exist_ok=True)
rows=[]
split_by_index={int(j):s for s in ['train','validation','test'] for j in d[s]}
for j,rid in enumerate(d['record_ids']):
    missing=d['x'][j,2]<.5
    gaps=runs(missing)
    rows.append({'record_id':int(rid),'original_class':int(d['y'][j]),'binary_class':int(d['y'][j]!=0),
        'split':split_by_index[j],'fhr_missing_fraction':float(missing.mean()),'missing_seconds':float(missing.sum()/4),
        'gap_count':len(gaps),'longest_gap_seconds':float(max([b-a for a,b in gaps] or [0])/4),
        'uc_missing_fraction':float((d['x'][j,3]<.5).mean())})
by_id={r['record_id']:r for r in rows}
def describe(rr):
    return {'n':len(rr),'mean_missing_percent':float(np.mean([r['fhr_missing_fraction']*100 for r in rr])),
        'median_missing_percent':float(np.median([r['fhr_missing_fraction']*100 for r in rr])),
        'over5percent_count':sum(r['fhr_missing_fraction']>.05 for r in rr),
        'over30second_gap_count':sum(r['longest_gap_seconds']>30 for r in rr)}
result={'dataset_sha256':summary['dataset_sha256'],'definition':'Invalid FHR: nonfinite, <=0, >250. Existing preprocessing mask. Descriptive post-hoc association, not causal evidence.',
    'all_binary':{str(k):describe([r for r in rows if r['binary_class']==k]) for k in [0,1]},
    'all_original':{str(k):describe([r for r in rows if r['original_class']==k]) for k in [0,1,2]},'examples':[], 'models':{}}
with zipfile.ZipFile(c['zip_path']) as z:
    for rid in [1108,1139,1155]:
        raw,meta=read_record(z,rid);a,b,_=step2_bounds(len(raw),meta['Pos. II.st.']);fhr=raw[a:b,0]
        r=dict(by_id[rid]);r.update({'zero_samples':int((fhr==0).sum()),'negative_samples':int((fhr<0).sum()),
            'over250_samples':int((fhr>250).sum()),'nonfinite_samples':int((~np.isfinite(fhr)).sum())})
        result['examples'].append(r)
paths={'highres_image':root/'runs/highres_image_seed42_v1/test_predictions.csv',
       'old_image':root/'runs/hybrid_20261014_173558_204_fe85bf/image/test_predictions.csv',
       'signal':root/'runs/hybrid_20261014_173558_204_fe85bf/signal/test_predictions.csv'}
for name,path in paths.items():
    predictions=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    rr=[]
    for p in predictions:
        r=dict(by_id[int(p['record_id'])]);assert r['split']=='test' and r['binary_class']==int(p['true_class'])
        r['predicted_class']=int(p['predicted_class']);r['correct']=r['binary_class']==r['predicted_class'];rr.append(r)
    def performance(ss):
        n=len(ss);normal=[r for r in ss if r['binary_class']==0];review=[r for r in ss if r['binary_class']==1]
        return {'n':n,'correct':sum(r['correct'] for r in ss),'accuracy':sum(r['correct'] for r in ss)/n if n else None,
            'normal_n':len(normal),'false_positives':sum(not r['correct'] for r in normal),
            'review_n':len(review),'false_negatives':sum(not r['correct'] for r in review)}
    result['models'][name]={'all':performance(rr),
        'missing_le_1pct':performance([r for r in rr if r['fhr_missing_fraction']<=.01]),
        'missing_1_to_5pct':performance([r for r in rr if .01<r['fhr_missing_fraction']<=.05]),
        'missing_gt_5pct':performance([r for r in rr if r['fhr_missing_fraction']>.05]),
        'correct_missingness':describe([r for r in rr if r['correct']]),
        'incorrect_missingness':describe([r for r in rr if not r['correct']])}
    write_csv(out/f'{name}_test.csv',rr)
write_csv(out/'all_records.csv',rows)
write_json(out/'analysis.json',result)
print(__import__('json').dumps(result,ensure_ascii=False,indent=2))
