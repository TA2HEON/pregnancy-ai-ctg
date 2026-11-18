import json,shutil
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv,sha256
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/agreement_prior_followup_20261029';MAIN=ROOT/'runs/baseline_stability_20261029'
def main():
    rr=json.loads((OUT/'results.json').read_text(encoding='utf-8'));au=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));assert len(rr)==5 and au['passed'];splits=json.loads((OUT/'split_audit.json').read_text(encoding='utf-8'));a=np.load(ROOT/'runs/expert_opinions_20261027/inputs.npz');ids=a['record_ids'];y=a['y'];idx={int(r):i for i,r in enumerate(ids)};assert len(splits)==50
    votes=np.array([np.bincount(v[v>=0],minlength=3) for v in a['expert_labels']]);conf=3*votes.max(1)>=2*votes.sum(1)
    for r in splits:
        tr=set(r['outer_train_ids']);fit=set(r['fit_ids']);te=set(r['test_ids']);assert fit<=tr and not tr&te and tr|te==set(ids);ti=np.array([idx[v] for v in r['outer_train_ids']]);fi=np.array([idx[v] for v in r['fit_ids']]);ratio=(np.bincount(y[ti],minlength=3)/len(ti))/(np.bincount(y[fi],minlength=3)/len(fi));assert np.allclose(ratio,r['prior_ratio'])
        if r['arm']=='agreement_context':assert fit=={v for v in tr if conf[idx[v]]}
        else:assert r['class_counts']==next(z['class_counts'] for z in splits if z['repeat']==r['repeat'] and z['fold']==r['fold'] and z['arm']=='agreement_context')
        o=np.load(OUT/f'repeat_{r["repeat"]:02d}/oof.npz');ii=np.array([idx[v] for v in r['test_ids']]);p=o[r['arm']][ii]*ratio;p/=p.sum(1,keepdims=True);assert np.allclose(p,o[r['arm']+'_prior_corrected'][ii])
    summary={};rows=[]
    for n in rr[0]['methods']:
        mm=[r['methods'][n] for r in rr];mean={k:float(np.mean([m[k] for m in mm])) for k in ['accuracy','path_tp','path_fp','additional_misses','new_path_detected']};mean['path_fn']=62-mean['path_tp'];summary[n]=dict(mean=mean,both_fn_fp_lower_repeats=sum(m['path_tp']>r['methods']['baseline36']['path_tp'] and m['path_fp']<r['methods']['baseline36']['path_fp'] for r,m in zip(rr,mm)))
        for r,m in zip(rr,mm):rows.append(dict(seed=r['seed'],method=n,path_fn=62-m['path_tp'],path_fp=m['path_fp'],accuracy=m['accuracy'],additional_misses=m['additional_misses']))
    for rep in range(1,6):
        o=np.load(OUT/f'repeat_{rep:02d}/oof.npz');b=o['baseline36'].argmax(1)
        for n,m in rr[rep-1]['methods'].items():
            p=o[n].argmax(1);assert m['path_tp']==int(sum((y==2)&(p==2)));assert m['path_fp']==int(sum((y!=2)&(p==2)));assert m['additional_misses']==int(sum((y==2)&(b==2)&(p!=2)))
    write_json(OUT/'summary.json',summary);write_csv(OUT/'comparison.csv',rows);write_json(OUT/'independent_audit.json',dict(passed=True,contexts_checked=50,training_only_prior_ratio_verified=True,adjusted_probabilities_recomputed=True,metrics_recomputed=True))
    # Repair copied descriptive boilerplate only; preserve original protocol and executed code.
    if not (OUT/'protocol_original_metadata.json').exists():
        shutil.copy2(OUT/'protocol.json',OUT/'protocol_original_metadata.json');p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));p['evaluation']='Executed5fold plans have seeds101,211,307,401,503 as stored from the beginning in plans and followup fields. These had not been used in the expert-agreement-context method; same previously explored CTU cohort. All candidates fixed before this followup evaluation.';p['ensemble']='This followup uses8 estimators only.32/64 belonged to previous experiment.';write_json(OUT/'protocol.json',p);write_json(OUT/'metadata_correction.json',dict(reason='Correct stale ensemble/seed prose copied from initial runner; executable plans, random seeds, predictions and models unchanged.',original_protocol_sha256=sha256(OUT/'protocol_original_metadata.json'),corrected_protocol_sha256=sha256(OUT/'protocol.json')))
    labels=dict(baseline36='기존36',agreement_context='의견 일치도 학습',agreement_context_prior_corrected='의견 일치도 학습 + 비율 보정',random_matched_context='무작위 대조군',random_matched_context_prior_corrected='무작위 대조군 + 비율 보정')
    block='<h2>후속: 학습 클래스 비율 보정 — 다른5개 시드</h2><p>앞 실험에서 의견 일치도 학습은 병적 발견과 오탐이 함께 증가했습니다. 학습 클래스 구성도 바뀌므로, 예측 점수에 원래 외부 학습 클래스 비율/선택한 학습 클래스 비율을 곱하고 다시 합1로 정규화하는 고정 보정을 테스트했습니다. 평가 라벨을 이용해 비율을 추정하지 않았습니다. 이 방법은 의견 일치도 학습에 아직 쓰지 않았던101·211·307·401·503에서 평가했으며, 같은 환자 자료의 추가 내부 비교입니다.</p><p>의견 일치도 선택은 클래스 내 파형 분포까지 바꿀 수 있으므로 순수한 사전확률 변화 가정이 성립한다고 보장할 수 없습니다. 보정은 실험적 가설이며, 단순 비율 조정으로 선택 편향을 해결했다는 주장이 아닙니다.</p><table><tr><th>방법</th><th>정확도</th><th>병적 누락/62</th><th>오탐/406</th><th>추가 누락</th></tr>'
    for n in ['baseline36','agreement_context','agreement_context_prior_corrected','random_matched_context','random_matched_context_prior_corrected']:
        m=summary[n]['mean'];block+=f'<tr><td>{labels[n]}</td><td>{m["accuracy"]:.2%}</td><td>{m["path_fn"]:.1f}</td><td>{m["path_fp"]:.1f}</td><td>{m["additional_misses"]:.1f}</td></tr>'
    block+='</table><p><strong>이번 후보들 중 기존36보다 누락과 오탐을 안정적으로 함께 줄이는 방법은 확보하지 못했습니다.</strong> 내부 앙상블64는 누락 평균이 같고 오탐이0.2건 줄었지만 기존 정답1회를 추가로 놓치고 다른1회를 새로 맞혔습니다. 의견 일치도 학습은 무작위 대조군보다는 낫지만 기존 대비 오탐이 늘었습니다. 후속 비율 보정은 오탐 증가를 줄이는 대신 병적 발견 이득도 잃었습니다. 기존 모델을 유지합니다.</p><p>첫 단계100개, 후속50개로 GPU 학습 문맥150개를 저장·재로딩했습니다. 후속 모델의 보정은 별도 학습 모델이 아니라 저장 확률에 대한 고정 계산입니다. 두 실험의 기록 분할·학습 집합·확률·라벨 비율·재로딩·집계 값을 검증했습니다.</p><p><a href="https://proceedings.mlr.press/v80/lipton18a.html">Label shift 연구</a>: 클래스별 입력 분포가 유지된다는 가정 참고. 이 논문의BBSE 추정기를 구현한 것은 아닙니다.</p>'
    source=(MAIN/'REPORT.html').read_text(encoding='utf-8');assert '</html>' in source;(MAIN/'REPORT.html').write_text(source.replace('</html>',block+'</html>'),encoding='utf-8');(OUT/'REPORT.html').write_text('<html lang="ko"><meta charset="utf-8"><title>의견 일치도 학습 비율 보정</title><body style="font:16px/1.8 sans-serif;max-width:1100px;margin:40px auto">'+block+'</body></html>',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
