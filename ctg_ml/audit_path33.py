"""Trace original CTU signals to cached inputs and audit the 33 predefined errors."""
import csv,json,zipfile
from pathlib import Path
import numpy as np
from ctg.data import load_config,load_dataset,read_record,step2_bounds,preprocess,annotation_votes,write_json,write_csv,sha256
from ctg.features import extract_features,runs
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/path33_audit_20261027'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return {int(r['record_id']):r for r in csv.DictReader(f)}
def main():
    OUT.mkdir(exist_ok=False)
    cfg=load_config(ROOT/'config.json');d,summary=load_dataset(cfg);ids=d['record_ids'];y=d['y'];x=d['x']
    prev=read(ROOT/'runs/fixed_features_gpu_20261026/base26_predictions.csv');manifest=read(Path(cfg['artifact_dir'])/'manifest.csv')
    source=json.loads((ROOT/'runs/method_search_gpu_20261026/protocol.json').read_text(encoding='utf-8'));names=source['feature_names']['base26'];cache=np.load(ROOT/'runs/method_search_gpu_20261026/inputs.npz')
    votes=annotation_votes(cfg['annotations_path']);target=[int(r) for r in ids if y[list(ids).index(r)]==2 and int(prev[int(r)]['predicted_class'])==1];assert len(target)==33
    raws=[];rows=[]
    with zipfile.ZipFile(cfg['zip_path']) as archive:
        for i,rid in enumerate(ids):
            rid=int(rid);signal,meta=read_record(archive,rid);start,end,boundary=step2_bounds(len(signal),meta['Pos. II.st.']);raw=signal[start:end];xx,quality=preprocess(raw)
            assert np.array_equal(xx,x[i]);assert int(manifest[rid]['start_sample'])==start and int(manifest[rid]['end_sample'])==end
            ff,nn=extract_features(xx);bf=ff[[nn.index(n) for n in names]];np.testing.assert_allclose(bf,cache['base26'][i],rtol=0,atol=0,equal_nan=True)
            f=raw[:,0];m=xx[2]>.5;sm=m.reshape(-1,4);v=np.array([votes[rid].get(c,0) for c in [1,2,3]]);assert v.argmax()==y[i]
            group='path_to_suspicious' if rid in target else ('path_correct' if y[i]==2 and int(prev[rid]['predicted_class'])==2 else ('path_to_normal' if y[i]==2 else 'other'))
            rows.append(dict(record_id=rid,group=group,label=int(y[i]),prediction=int(prev[rid]['predicted_class']),start_sample=start,end_sample=end,start_min=start/240,end_min=end/240,boundary_source=boundary,raw_samples=len(signal),normal_votes=int(v[0]),suspicious_votes=int(v[1]),pathological_votes=int(v[2]),path_support=float(v[2]/v.sum()),fhr_valid_fraction=float(m.mean()),longest_invalid_seconds=max([b-a for a,b in runs(~m)] or [0])/4,partial_seconds=int(sum(sm.any(1)&~sm.all(1))),recoverable_half_seconds=int(sum((sm.sum(1)>=2)&~sm.all(1))),low_positive_seconds=float(sum(m&(f<50))/4),jump_over25_count=int(sum((abs(np.diff(f))>25)&m[:-1]&m[1:])),first5_valid_fraction=float(m[:1200].mean()),first5_low110_seconds=float(sum(m[:1200]&(f[:1200]<110))/4),missing_base_features=int(sum(~np.isfinite(bf))),**{n:float(z) if np.isfinite(z) else None for n,z in zip(names,bf) if n not in ['fhr_valid_fraction']}))
            raws.append(raw)
    write_csv(OUT/'all_record_audit.csv',rows);write_csv(OUT/'target33_audit.csv',[r for r in rows if r['record_id'] in target]);np.savez_compressed(OUT/'raw_windows.npz',record_ids=ids,raw=np.stack(raws))
    groups={}
    for group in ['path_to_suspicious','path_correct','path_to_normal','other']:
        rr=[r for r in rows if r['group']==group]
        groups[group]=dict(n=len(rr),no_stage2=sum(r['boundary_source']=='record_end_no_stage2' for r in rr),median={k:float(np.median([r[k] for r in rr])) for k in ['path_support','fhr_valid_fraction','longest_invalid_seconds','partial_seconds','recoverable_half_seconds','jump_over25_count','fhr_median_minute_p90_range','fhr_std']},with_low_positive=sum(r['low_positive_seconds']>0 for r in rr),with_missing_base_features=sum(r['missing_base_features']>0 for r in rr))
    write_json(OUT/'audit.json',dict(target_ids=target,records=468,raw_cache_exact_matches=468,base26_cache_exact_matches=468,label_matches=468,manifest_bounds_matches=468,interpolation_used=False,clinical_alignment='Step2 definition consistent with last30min of stage I. No independent per-annotation sample timestamps available; -1 boundary uses record-end convention.',groups=groups,source_hashes=summary['source_sha256'],dataset_sha256=summary['dataset_sha256'],script_sha256=sha256(__file__)))
    print(json.dumps(groups,indent=2))
if __name__=='__main__':main()
