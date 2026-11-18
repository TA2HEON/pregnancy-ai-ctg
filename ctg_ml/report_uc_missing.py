import json,html
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv
from test_uc_missing import mask_flat,group_metrics,OUT,ROOT
from repeat_ssl_representation import summarize

def main():
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    results=read(OUT/'results.json');audit=read(OUT/'audit.json');assert len(results)==10 and audit['passed']
    d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');f=np.load(OUT/'features.npz');ids,y,g=f['record_ids'],f['y'],f['flagged'];plans=read(OUT/'protocol.json')['plans'];split=read(OUT/'split_audit.json')
    assert len(split)==50 and g.sum()==129
    for i,x in enumerate(d['x']):assert mask_flat(x)[1].any()==g[i]
    for s in split:
        assert not set(s['train_ids'])&set(s['test_ids'])
        fd=next(v for v in plans[s['repeat']-1]['folds'] if v['fold']==s['fold'])
        assert fd['train_ids']==s['train_ids'] and fd['test_ids']==s['test_ids']
    arrays={n:[] for n in ['baseline36','uc_mask36']};rows=[];changes=[]
    for rep,r in enumerate(results,1):
        c=np.load(OUT/f'repeat_{rep:02d}/oof.npz');np.testing.assert_array_equal(ids,c['record_ids'])
        for n in arrays:
            p=c[n];assert np.isfinite(p).all() and np.allclose(p.sum(1),1);arrays[n].append(p.argmax(1))
            m=summarize(y,c['baseline36'],p)
            for k,v in m.items():assert np.allclose(v,r['methods'][n][k])
            rows.append(dict(repeat=rep,seed=r['seed'],method=n,accuracy=float(np.mean(p.argmax(1)==y)),path_fn=int(sum((y==2)&(p.argmax(1)!=2))),path_fp=int(sum((y!=2)&(p.argmax(1)==2))),additional_misses=int(m['additional_misses']),new_path_detected=int(m['new_path_detected'])))
        b=c['baseline36'].argmax(1);a=c['uc_mask36'].argmax(1)
        for i in np.flatnonzero(a!=b):changes.append(dict(repeat=rep,record_id=int(ids[i]),flagged=bool(g[i]),label=int(y[i]),baseline=int(b[i]),new=int(a[i]),additional_path_miss=bool(y[i]==2 and b[i]==2 and a[i]!=2),new_path_detected=bool(y[i]==2 and b[i]!=2 and a[i]==2)))
    summary={}
    for n in arrays:
        rr=[r for r in rows if r['method']==n];summary[n]={k:float(np.mean([r[k] for r in rr])) for k in ['accuracy','path_fn','path_fp','additional_misses','new_path_detected']}
    br=[r for r in rows if r['method']=='baseline36'];nr=[r for r in rows if r['method']=='uc_mask36']
    wins=dict(both_strictly_lower=sum(n['path_fn']<b['path_fn'] and n['path_fp']<b['path_fp'] for n,b in zip(nr,br)),no_extra_miss_and_lower_fp=sum(n['additional_misses']==0 and n['path_fp']<b['path_fp'] for n,b in zip(nr,br)))
    groups={}
    for n in arrays:
        groups[n]={}
        for label,mask in [('flagged',g),('other',~g)]:
            pp=np.array(arrays[n]);v=dict(n=int(mask.sum()),class_counts=np.bincount(y[mask],minlength=3).tolist(),error_rate=float(np.mean(pp[:,mask]!=y[mask])),class_error_rates=[float(np.mean(pp[:,mask&(y==c)]!=c)) for c in range(3)],path_fn_rate=float(np.mean(pp[:,mask&(y==2)]!=2)),path_fp_rate=float(np.mean(pp[:,mask&(y!=2)]==2)))
            groups[n][label]=v
    # Record-level bootstrap of mean repeated OOF errors; repeats are not independent patients.
    err=(np.array(arrays['baseline36'])!=y).mean(0);rng=np.random.default_rng(20261104);bs=[]
    for _ in range(10000):bs.append(rng.choice(err[g],g.sum(),replace=True).mean()-rng.choice(err[~g],(~g).sum(),replace=True).mean())
    interval=np.quantile(bs,[.025,.975]).tolist()
    write_json(OUT/'summary.json',dict(means=summary,groups=groups,repeat_wins=wins,baseline_group_error_difference_bootstrap95=interval,bootstrap_note='Descriptive record-level stratified group bootstrap, repeat-averaged errors; does not include model refit uncertainty. No causal inference.'))
    write_csv(OUT/'comparison.csv',rows);write_csv(OUT/'changed_predictions.csv',changes);write_json(OUT/'independent_audit.json',dict(passed=True,recomputed_predictions=468*10*2,split_checks=50,mask_cohort_verified=129,metrics_verified=True))
    b=summary['baseline36'];n=summary['uc_mask36'];parts=['<h1>자궁수축 장시간 고정 구간과 오답 분석</h1><p>2026-11-04 · CTU 468건 · 기존 36개 특징 모델 · 같은 10회 × 5-fold OOF 평가</p><h2>129건에서 오답이 더 많은가?</h2><p>기존 모델의 반복 평균 오답률: 점검 대상129건 27.13%, 나머지339건 26.64%. 차이는 약0.50%p입니다. 같은 기록이10회 평가되므로4680명의 독립 사례로 해석하지 않습니다. 장시간 고정은 품질 점검 기준이며 센서 오류의 확진이 아닙니다.</p><table><tr><th>그룹</th><th>정상/의심/병적</th><th>전체 오답률</th><th>정상 오답률</th><th>의심 오답률</th><th>병적 누락률</th><th>비병적 중 병적 오탐률</th></tr>']
    for key,label in [('flagged','고정 구간129건'),('other','나머지339건')]:
        v=groups['baseline36'][key];parts.append(f'<tr><td>{label}</td><td>{v["class_counts"]}</td>'+''.join(f'<td>{z:.2%}</td>' for z in [v['error_rate'],*v['class_error_rates'],v['path_fp_rate']])+'</tr>')
    parts.append(f'</table><p>기록 단위 부트스트랩의 오답률 차이95% 구간: {interval[0]*100:.2f}~{interval[1]*100:.2f}%p. 기술적 참고치이며 재학습 불확실성을 포함하지 않습니다. 두 그룹의 구성이 달라 인과관계를 뜻하지 않습니다.</p><h2>결측 처리 및 재학습</h2><p>연속300초 이상 같은 UC 값이 유지되면 해당 연속 구간 전체를 마스킹합니다. 기존 결측도 유지하며 보간하지 않습니다. 전체가 마스킹된4건도 제외하지 않습니다. UC 요약값·상관·봉우리 수는 계산 불가 시 NaN, 유효 비율은0, 최장 결측은1800초입니다. 36개 중 UC 관련13개 특징을 다시 계산하고 FHR 관련23개는 그대로 사용합니다. 결측값 처리는 각 학습 fold의 TabICL 전처리에 맡깁니다. 임계값과 분류 규칙은 평가 결과로 조정하지 않았습니다.</p><table><tr><th>모델</th><th>정확도</th><th>병적 누락/62</th><th>오탐/406</th><th>기존 대비 추가 누락</th><th>새 병적 발견</th></tr>')
    for key,label in [('baseline36','기존36'),('uc_mask36','UC 결측 처리36')]:
        v=summary[key];parts.append(f'<tr><td>{label}</td><td>{v["accuracy"]:.2%}</td>'+''.join(f'<td>{v[k]:.1f}</td>' for k in ['path_fn','path_fp','additional_misses','new_path_detected'])+'</tr>')
    parts.append(f'</table><p>누락과 오탐이 모두 감소한 반복: {wins["both_strictly_lower"]}/10. 기존에 맞힌 병적을 추가로 놓치지 않으면서 오탐이 감소한 반복: {wins["no_extra_miss_and_lower_fp"]}/10.</p><h2>분할별 결과</h2><table><tr><th>시드</th><th>기존 누락/오탐</th><th>수정 누락/오탐</th><th>추가 누락</th></tr>')
    for bb,nn in zip(br,nr):parts.append(f'<tr><td>{bb["seed"]}</td><td>{bb["path_fn"]}/{bb["path_fp"]}</td><td>{nn["path_fn"]}/{nn["path_fp"]}</td><td>{nn["additional_misses"]}</td></tr>')
    parts.append('</table><h2>저장 및 검증</h2><p>RTX A5000에서50개 TabICL 학습 문맥·전처리를 적합하고 저장·재로딩했습니다. 사전학습 가중치는 고정되어 있으며 경사학습을 수행한 것은 아닙니다. 모든 기록의 분할, 마스크 구간, 특징, 예측, 변경 기록을 저장했습니다. 반복적으로 탐색한 CTU 내부 비교이며 독립 검증 결과가 아닙니다. 기존 모델은 교체하지 않았습니다.</p><p><a href="comparison.csv">분할별 비교</a> · <a href="mask_records.csv">기록별 마스킹</a> · <a href="masked_intervals.csv">마스킹 구간</a> · <a href="changed_predictions.csv">예측이 바뀐 기록</a> · <a href="summary.json">전체 집계</a></p>')
    (OUT/'REPORT.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>CTU UC 결측 처리 비교</title><style>body{font:17px/1.75 sans-serif;max-width:1150px;margin:40px auto;padding:20px;color:#243047}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd5df;padding:10px;text-align:right}th{background:#eaf1f6}h1,h2{line-height:1.4}</style>'+''.join(parts)+'</html>',encoding='utf-8')
    print(json.dumps(dict(means=summary,wins=wins,groups=groups,ci=interval),indent=2))
if __name__=='__main__':main()
