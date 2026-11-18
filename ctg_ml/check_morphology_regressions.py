"""Regression and saved-output audits, independent of classifier fitting."""
import csv,json
from pathlib import Path
import numpy as np
from ctg.morphology_detector import detect,self_test
from ctg.data import write_json
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/detector_morphology_20261027/final_nonoverlap'
def main():
    d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');tested=[]
    for rid in [1028,1045]:
        i=int(np.flatnonzero(d['record_ids']==rid)[0]);_,dd=detect(d['x'][i]);ev=dd['events'];assert all(b['start']>=a['end'] for a,b in zip(ev,ev[1:]));assert all(dd['m'][e['start']:e['end']].all() for e in ev);tested.append(rid)
    write_json(OUT/'regression_tests.json',dict(**self_test(),former_overlap_records_checked=tested))
    if not (OUT/'audit.json').exists():print('Regression tests passed; final metrics not yet complete');return
    splits=json.loads((OUT/'split_audit.json').read_text(encoding='utf-8'));rr=json.loads((OUT/'results.json').read_text(encoding='utf-8'));a=np.load(OUT/'features.npz');base=np.load(ROOT/'runs/falsepath19_20261027/features.npz');ids=a['record_ids'];y=a['y'];assert np.array_equal(ids,base['record_ids']) and np.array_equal(y,base['y']);assert len(splits)==50 and len(rr)==10
    for n in ['old_detector48','revised_detector48']:assert np.allclose(a[n][:,:36],base['temporal36'],equal_nan=True)
    for rep in range(1,11):
        folds=[s for s in splits if s['repeat']==rep];te=[rid for f in folds for rid in f['test_ids']];assert len(te)==468 and set(te)==set(ids)
        assert all(not set(f['train_ids'])&set(f['test_ids']) and set(f['train_ids'])|set(f['test_ids'])==set(ids) for f in folds)
        pp=np.load(OUT/f'repeat_{rep:02d}/oof.npz');b=pp['baseline36'].argmax(1)
        for n in ['baseline36','old_detector48','revised_detector48']:
            p=pp[n].argmax(1);m=rr[rep-1]['methods'][n];assert np.allclose(pp[n].sum(1),1);assert m['path_tp']==int(sum((y==2)&(p==2)));assert m['path_fp']==int(sum((y!=2)&(p==2)));assert m['additional_misses']==int(sum((y==2)&(b==2)&(p!=2)))
    from collections import defaultdict
    events=defaultdict(list)
    for r in csv.DictReader((OUT/'new_events.csv').open(encoding='utf-8-sig')):events[int(r['record_id'])].append(r)
    for rid,ev in events.items():assert all(int(b['start'])>=int(a['end']) for a,b in zip(ev,ev[1:]))
    write_json(OUT/'independent_audit.json',dict(passed=True,matched_original36_and_labels=True,repeats_checked=10,unique_test_records_per_repeat=468,split_overlap=0,metrics_recomputed_from_saved_predictions=True,all_saved_events_nonoverlapping=True,former_overlap_regressions_passed=tested));print('Independent final audit passed')
if __name__=='__main__':main()
