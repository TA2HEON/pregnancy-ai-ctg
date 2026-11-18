import csv, collections, json, zipfile, hashlib
from pathlib import Path

root=Path(__file__).parent
source=root/'ExpertAnnCTU-UHB-CTG_20150203.csv'
rows=[{k:int(v.strip()) for k,v in r.items()} for r in csv.DictReader(source.open(encoding='utf-8-sig'))]
groups=collections.defaultdict(list)
for row in rows:
    groups[row['rec_id'],row['expert_id']].append(row)
with zipfile.ZipFile(r'C:/Users/user/Downloads/ctu-chb-intrapartum-cardiotocography-database-1.0.0.zip') as z:
    ids=sorted(int(Path(n).stem) for n in z.namelist() if n.endswith('.hea'))
assert set(r['rec_id'] for r in rows)==set(ids)
assert all(r['expert_id'] in range(1,10) for r in rows)
assert all(r[f'eval_step{s}'] in [-1,1,2,3] for r in rows for s in range(1,5))
detail=[]
stats={}
for mode in ['first','last']:
    selected=[rs[0 if mode=='first' else -1] for rs in groups.values()]
    byrec=collections.defaultdict(list)
    for r in selected: byrec[r['rec_id']].append(r)
    stats[mode]={}
    for step in [1,2,3]:
        count=collections.Counter();strict=collections.Counter();votesdist=collections.Counter()
        for rid in ids:
            votes=collections.Counter(r[f'eval_step{step}'] for r in byrec[rid])
            valid=sum(votes[k] for k in [1,2,3]);votesdist[valid]+=1
            top=max(votes[k] for k in [1,2,3]); winners=[k for k in [1,2,3] if votes[k]==top]
            label=str(winners[0]) if valid and len(winners)==1 else ('no_valid_vote' if not valid else 'tie')
            strict_label=str(winners[0]) if valid and top>valid/2 else ('no_valid_vote' if not valid else 'no_majority')
            count[label]+=1;strict[strict_label]+=1
            if mode=='first':detail.append({'record_id':rid,'step':step,'normal_votes':votes[1],'suspicious_votes':votes[2],'pathological_votes':votes[3],'uninterpretable_votes':votes[-1],'valid_votes':valid,'plurality_label':label,'strict_majority_label':strict_label,'top_vote_fraction':round(top/valid,6) if valid else ''})
        assert sum(count.values())==552
        stats[mode][step]={'plurality':dict(count),'strict_majority':dict(strict),'valid_voters_distribution':dict(sorted(votesdist.items()))}
summary={'source_url':'https://people.ciirc.cvut.cz/~spilkjir/files/ExpertAnnCTU-UHB-CTG_20150203.csv','sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'raw_rows':len(rows),'records':len(ids),'unique_record_expert_pairs':len(groups),'pairs_with_repeats':sum(len(v)>1 for v in groups.values()),'extra_repeat_rows':len(rows)-len(groups),'results':stats}
(root/'expert_label_counts.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
with (root/'expert_label_votes_by_record.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(detail[0]));writer.writeheader();writer.writerows(detail)
print(json.dumps(summary,indent=2))
