"""Descriptive OOF error audit; no selection, relabeling, exclusion or fitting."""
import csv,json,os,html
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv,sha256

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs/tabiclv2_binary_majority_20261021'
OUT=ROOT/'reports/binary_majority_errors_20261026'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    OUT.mkdir(exist_ok=False,parents=True)
    pairs=read(RUN/'paired_predictions.csv');votes={int(r['record_id']):r for r in read(RUN/'label_changes_all468.csv')}
    pre={int(r['record_id']):r for r in read(RUN/'pretrained_oof_predictions.csv')}
    old={int(r['record_id']):r for r in read(ROOT/'reports/tabicl_error_audit_20261019/all_records.csv')}
    d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');ix={int(r):i for i,r in enumerate(d['record_ids'])}
    f=np.load(RUN/'derived_labels_and_features.npz');fi={int(r):i for i,r in enumerate(f['record_ids'])}
    protocol=json.loads((RUN/'protocol.json').read_text(encoding='utf-8'));names=protocol['feature_names']
    paths=[RUN/'paired_predictions.csv',RUN/'label_changes_all468.csv',RUN/'derived_labels_and_features.npz',RUN/'pretrained_oof_predictions.csv',ROOT/'artifacts/step2_plurality/dataset.npz']
    sourcehash={str(p):sha256(p) for p in paths}
    rows=[]
    for p in pairs:
        rid=int(p['record_id']);v=votes[rid];i=ix[rid];y=int(p['new_label']);prob=float(p['new_score']);nv=int(v['normal_votes']);rv=int(v['review_votes'])
        assert y==int(rv>nv) and nv!=rv and y==int(f['y'][fi[rid]])
        wrong=int(prob>=.5)!=y;oldwrong=int(float(p['old_score'])>=.5)!=y
        a=d['x'][i];fv=f['features'][fi[rid]]
        row=dict(record_id=rid,fold=int(p['fold']),true_class=y,original_class=int(d['y'][i]),score=prob,wrong=wrong,error_type='false_positive' if wrong and y==0 else 'false_negative' if wrong else 'correct',old_wrong=oldwrong,transition='persistent_error' if wrong and oldwrong else 'new_error' if wrong else 'corrected' if oldwrong else 'both_correct',normal_votes=nv,suspicious_votes=int(v['suspicious_votes']),pathological_votes=int(v['pathological_votes']),support=max(nv,rv)/(nv+rv),vote_margin=abs(nv-rv),changed_label=v['changed']=='True',pretrained_wrong=int(float(pre[rid]['review_score'])>=.5)!=y,fhr_valid=float(a[2].mean()),uc_valid=float(a[3].mean()),fhr_gap=float(fv[names.index('fhr_longest_invalid_seconds')]),uc_zero_fraction=float(np.mean((a[1]==0)&(a[3]>0))),missing_features=int(np.isnan(fv).sum()),near_threshold=abs(prob-.5)<=.1,confident_error=wrong and (prob>=.8 if y==0 else prob<=.2),xgboost_wrong_new_label=(float(old[rid]['xgboost_score'])>=.5)!=y,ensemble_wrong_new_label=(float(old[rid]['ensemble_score'])>=.5)!=y)
        rows.append(row)
    assert len(rows)==466 and sum(r['wrong'] for r in rows)==83
    def group(label,pred):
        rr=[r for r in rows if pred(r)];n=len(rr);e=sum(r['wrong'] for r in rr)
        return dict(group=label,n=n,errors=e,error_rate=e/n if n else None,normal_n=sum(r['true_class']==0 for r in rr),review_n=sum(r['true_class']==1 for r in rr))
    tables={
      'class':[group('정상',lambda r:r['true_class']==0),group('의심+병적',lambda r:r['true_class']==1)],
      'original_class':[group(name,lambda r,i=i:r['original_class']==i) for i,name in enumerate(['기존 정상','기존 의심','기존 병적'])],
      'support':[group(name,lambda r,lo=lo,hi=hi:lo<=r['support']<hi) for name,lo,hi in [('지지 < 2/3',0,2/3),('2/3 ≤ 지지 < 80%',2/3,.8),('지지 ≥ 80%',.8,1.01)]],
      'quality':[group(name,lambda r,lo=lo,hi=hi:lo<=r['fhr_valid']<hi) for name,lo,hi in [('FHR 유효 < 80%',0,.8),('80% ≤ FHR 유효 < 90%',.8,.9),('FHR 유효 ≥ 90%',.9,1.01)]],
      'class_support':[group(f'{name} / 지지 {level}',lambda r,y=y,high=high:r['true_class']==y and (r['support']>=.8)==high) for y,name in [(0,'정상'),(1,'의심+병적')] for high,level in [(False,'<80%'),(True,'≥80%')]],
      'class_quality':[group(f'{name} / FHR 유효 {level}',lambda r,y=y,high=high:r['true_class']==y and (r['fhr_valid']>=.8)==high) for y,name in [(0,'정상'),(1,'의심+병적')] for high,level in [(False,'<80%'),(True,'≥80%')]],
      'support_quality':[group(f'지지 {s} / FHR 유효 {q}',lambda r,hs=hs,hq=hq:(r['support']>=.8)==hs and (r['fhr_valid']>=.9)==hq) for hs,s in [(False,'<80%'),(True,'≥80%')] for hq,q in [(False,'<90%'),(True,'≥90%')]],
      'gap':[group(name,lambda r,lo=lo,hi=hi:lo<=r['fhr_gap']<hi) for name,lo,hi in [('최장 FHR 결측 <60초',0,60),('60~180초',60,180),('180초 이상',180,1801)]],
      'threshold':[group('0.4~0.6 경계 점수',lambda r:r['near_threshold']),group('경계 밖',lambda r:not r['near_threshold'])],
      'fold':[group(f'분할 {k}',lambda r,k=k:r['fold']==k) for k in range(1,6)],
      'label_change':[group('정답 변경 11건',lambda r:r['changed_label']),group('정답 유지',lambda r:not r['changed_label'])]
    }
    feature_rows=[]
    for y in [0,1]:
        er=[fi[r['record_id']] for r in rows if r['true_class']==y and r['wrong']];ok=[fi[r['record_id']] for r in rows if r['true_class']==y and not r['wrong']]
        for j,name in enumerate(names):
            a=f['features'][er,j];b=f['features'][ok,j];a=a[np.isfinite(a)];b=b[np.isfinite(b)]
            denom=np.sqrt((np.var(a,ddof=1)+np.var(b,ddof=1))/2)
            effect=float((np.mean(a)-np.mean(b))/denom) if denom>0 else 0.
            feature_rows.append(dict(true_class=y,feature=name,error_n=len(a),correct_n=len(b),error_median=float(np.median(a)),correct_median=float(np.median(b)),error_mean=float(np.mean(a)),correct_mean=float(np.mean(b)),standardized_mean_difference=effect))
    feature_rows.sort(key=lambda r:(r['true_class'],-abs(r['standardized_mean_difference'])))
    errors=[r for r in rows if r['wrong']];strong=[r for r in errors if r['support']>=.8]
    summary=dict(n=466,errors=83,false_positive=sum(r['error_type']=='false_positive' for r in rows),false_negative=sum(r['error_type']=='false_negative' for r in rows),persistent_errors=sum(r['transition']=='persistent_error' for r in rows),new_errors=sum(r['transition']=='new_error' for r in rows),corrected=sum(r['transition']=='corrected' for r in rows),low_support_errors=sum(r['support']<.8 for r in errors),high_support_errors=len(strong),high_support_error_ids=[r['record_id'] for r in strong],confident_errors=sum(r['confident_error'] for r in rows),near_threshold_errors=sum(r['near_threshold'] for r in errors),errors_with_missing_features=sum(r['missing_features']>0 for r in errors),all_three_wrong=sum(r['wrong'] and r['xgboost_wrong_new_label'] and r['ensemble_wrong_new_label'] for r in rows),tabicl_wrong_others_both_correct=sum(r['wrong'] and not r['xgboost_wrong_new_label'] and not r['ensemble_wrong_new_label'] for r in rows),finetune_fixed=sum(r['pretrained_wrong'] and not r['wrong'] for r in rows),finetune_broke=sum(not r['pretrained_wrong'] and r['wrong'] for r in rows))
    write_csv(OUT/'all466.csv',rows);write_csv(OUT/'errors83.csv',errors);write_csv(OUT/'high_support_errors.csv',strong);write_csv(OUT/'feature_comparison_by_class.csv',feature_rows)
    write_csv(OUT/'changes24.csv',[r for r in rows if r['transition'] in ['new_error','corrected']])
    write_json(OUT/'analysis.json',dict(summary=summary,tables=tables,source_hashes=sourcehash,exploratory=True,no_training=True,no_exclusions=True))
    os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for ax,key,title in zip(axes,['support','quality','class'],['전문가 이진 합의','신호 유효 비율','이진 정답별']):
        rr=tables[key];bars=ax.bar(range(len(rr)),[100*r['error_rate'] for r in rr],color='#327d96');ax.bar_label(bars,labels=[f"{r['errors']}/{r['n']}\n{100*r['error_rate']:.1f}%" for r in rr],padding=4);ax.set(xticks=range(len(rr)),xticklabels=[r['group'] for r in rr],ylim=(0,65),title=title,ylabel='오류율 (%)');ax.tick_params(axis='x',labelsize=9)
    fig.suptitle('이진 다수결 모델 · 466건 중 오답 83건 · 사후 기술 통계');fig.savefig(OUT/'error_groups.png',dpi=140);plt.close(fig)
    # Deterministic high-support exemplars and same-class high-support controls.
    selected=[]
    for y in [0,1]:
        rr=sorted([r for r in strong if r['true_class']==y],key=lambda r:(-abs(r['score']-.5),r['record_id']))[:2]
        selected+=rr
    used=set();pairs=[]
    for r in selected:
        candidates=[c for c in rows if not c['wrong'] and c['true_class']==r['true_class'] and c['support']>=.8 and c['record_id'] not in used]
        c=min(candidates,key=lambda c:(abs(c['fhr_valid']-r['fhr_valid']),c['record_id']));used.add(c['record_id']);pairs.append(dict(error_id=r['record_id'],control_id=c['record_id']))
        fig,axs=plt.subplots(2,2,figsize=(14,6),sharex=True,sharey='row',layout='constrained')
        for j,q in enumerate([r,c]):
            a=d['x'][ix[q['record_id']]];t=np.arange(7200)/240
            axs[0,j].plot(t,np.where(a[2]>0,a[0]*50+140,np.nan),lw=.55);axs[0,j].set(ylim=(40,230),ylabel='FHR',title=f"{'오답' if j==0 else '정답 비교'} {q['record_id']} · 정답 {q['true_class']} · 점수 {q['score']:.3f}\n정상/의심/병적 표 {q['normal_votes']}/{q['suspicious_votes']}/{q['pathological_votes']}")
            axs[1,j].plot(t,np.where(a[3]>0,a[1]*100,np.nan),lw=.55,color='#a5722a');axs[1,j].set(ylabel='UC',xlabel='입력 구간 (분)',ylim=(0,200))
            for ax in axs[:,j]:ax.grid(alpha=.2)
        fig.savefig(OUT/f"case_{r['record_id']}.png",dpi=130);plt.close(fig)
    write_json(OUT/'example_pairs.json',pairs)
    def table(rr):
        return '<table><tr><th>구분</th><th>전체</th><th>오답</th><th>오류율</th></tr>'+''.join(f"<tr><td>{r['group']}</td><td>{r['n']}</td><td>{r['errors']}</td><td>{r['error_rate']:.1%}</td></tr>" if r['n'] else f"<tr><td>{r['group']}</td><td>0</td><td>0</td><td>—</td></tr>" for r in rr)+'</table>'
    sections=''.join(f'<section><h2>{html.escape(key)}</h2>{table(value)}</section>' for key,value in tables.items())
    featurehtml=''
    for y in [0,1]:
        rr=[r for r in feature_rows if r['true_class']==y][:8]
        featurehtml+=f'<h3>정답 {"정상" if y==0 else "의심+병적"}: 오답 대 정답</h3><table><tr><th>특징</th><th>오답 중앙값</th><th>정답 중앙값</th><th>표준화 평균차</th></tr>'+''.join(f"<tr><td>{r['feature']}</td><td>{r['error_median']:.4g}</td><td>{r['correct_median']:.4g}</td><td>{r['standardized_mean_difference']:.3f}</td></tr>" for r in rr)+'</table>'
    doc=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>재학습 모델 오답 83건</title><style>body{{max-width:1150px;margin:30px auto;padding:20px;background:#f3f6fa;color:#20354b;font:16px/1.7 'Malgun Gothic',sans-serif}}section{{background:white;padding:22px;margin:20px 0;border-radius:12px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}img{{width:100%}}a{{color:#006b89}}</style><h1>이진 다수결 재학습 모델 · 오답 83건 분석</h1><p>2026-10-26 · 고정 OOF 결과 사후 분석 · 추가 학습 없음</p><section><h2>핵심 수치</h2><p>정상 177건 중 오탐 43건, 의심+병적 289건 중 누락 40건. 기존 모델과 공통 오답 {summary['persistent_errors']}건, 새 오답 12건, 수정된 오답 12건.</p><p>전문가 지지 80% 미만 오답 {summary['low_support_errors']}건, 80% 이상 오답 {summary['high_support_errors']}건. 점수 0.4~0.6인 오답 {summary['near_threshold_errors']}건, 반대 정답 쪽으로 0.8 이상 점수를 준 오답 {summary['confident_errors']}건. 합의율은 의학적 정답 확률이 아닙니다.</p></section><img src="error_groups.png">{sections}<section><h2>같은 정답 클래스 안의 특징 비교</h2><p>각 클래스에서 오답군과 정답군을 비교했습니다. 표준화 평균차의 절댓값 순서이며 통계적 유의성, 원인, 모델 중요도 순위가 아닙니다. 26개 특징의 다중 사후 비교이고 상관된 특징들이 있습니다. 전체 표준편차·차분 RMS는 임상적 STV가 아닙니다.</p>{featurehtml}</section><section><h2>모델 간 비교</h2><p>기존 XGBoost·앙상블도 함께 틀린 기록 {summary['all_three_wrong']}건. 이번 TabICL은 틀리고 다른 두 모델은 맞힌 기록 {summary['tabicl_wrong_others_both_correct']}건. 이 두 비교 모델은 새 라벨로 재학습하지 않았으므로 탐색적 비교입니다. 새 라벨에서 미세조정 전 대비 맞게 바뀐 기록 {summary['finetune_fixed']}건, 틀리게 바뀐 기록 {summary['finetune_broke']}건.</p></section><section><h2>전문가 지지가 높은 오답과 정답 비교</h2><p>각 이진 클래스에서 임계값과 가장 멀리 떨어진 고합의 오답 최대 2건을 선택했습니다. 정답 비교는 같은 클래스·합의 ≥80%에서 FHR 유효 비율 차이가 가장 작은 기록을 중복 없이 선택했습니다. 그림은 진단 판정을 새로 내린 결과가 아닙니다.</p>'''+''.join(f"<img src='case_{r['error_id']}.png'>" for r in pairs)+'''</section><section><h2>해석 한계</h2><p>반복 관찰한 내부 코호트의 기술 통계입니다. 하위집단 제거 후 성능을 전체 성능처럼 보고하지 않습니다. 현재 테스트 점수로 임계값·특징을 고르지 않았습니다. 개선 후보는 내부 검증에서 선택하고 별도 환자 데이터에서 검증해야 합니다.</p><p><a href="errors83.csv">오답 83건</a> · <a href="high_support_errors.csv">고합의 오답</a> · <a href="changes24.csv">바뀐 예측 24건</a> · <a href="feature_comparison_by_class.csv">특징 비교</a> · <a href="analysis.json">전체 통계</a></p></section></html>'''
    (OUT/'REPORT.html').write_text(doc,encoding='utf-8')
    assert all(sha256(p)==h for p,h in sourcehash.items())
    print(json.dumps(dict(summary=summary,tables=tables,topfeatures={str(y):[r for r in feature_rows if r['true_class']==y][:5] for y in [0,1]}),ensure_ascii=True,indent=2))

if __name__=='__main__':main()
