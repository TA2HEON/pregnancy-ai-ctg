"""Descriptive audit of fixed OOF errors. No fitting, relabeling or exclusion."""
import csv,json,os
from pathlib import Path
import numpy as np
from ctg.data import annotation_votes,consensus,write_json,write_csv,sha256

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports/tabicl_error_audit_20261019'
RUN=ROOT/'runs/tabiclv2_finetune_cpu_20261019'
os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    assert len(rows)==468 and len({r['record_id'] for r in rows})==468
    return {int(r['record_id']):r for r in rows}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths={'tabicl':RUN/'finetuned_oof_predictions.csv',
           'xgboost':ROOT/'runs/feature_groups_v1/no_event26_oof_predictions.csv',
           'ensemble':ROOT/'runs/broad_nested_local_v1/ensemble_half_oof_predictions.csv'}
    predictions={k:read(p) for k,p in paths.items()}
    data=np.load(ROOT/'artifacts/step2_plurality/dataset.npz')
    features=np.load(ROOT/'runs/broad_nested_local_v1/features.npz')
    np.testing.assert_array_equal(data['record_ids'],features['record_ids'])
    protocol=json.loads((ROOT/'runs/broad_nested_local_v1/protocol.json').read_text(encoding='utf-8'))
    names=protocol['feature_names']['all34']
    votes=annotation_votes(ROOT.parent/'ExpertAnnCTU-UHB-CTG_20150203.csv','first',2)
    rows=[]
    for j,rid in enumerate(data['record_ids']):
        rid=int(rid);v=votes[rid];label,reason=consensus(v,'plurality',5)
        assert reason=='included' and label==int(data['y'][j])
        y=int(label!=0);valid=sum(v.get(i,0) for i in [1,2,3]);nv=v.get(1,0);rv=v.get(2,0)+v.get(3,0)
        row=dict(record_id=rid,fold=int(predictions['tabicl'][rid]['fold']),original_class=label,true_class=y,
            normal_votes=nv,suspicious_votes=v.get(2,0),pathological_votes=v.get(3,0),uninterpretable_votes=v.get(-1,0),valid_experts=valid,
            three_class_agreement=max(v.get(i,0) for i in [1,2,3])/valid,
            binary_label_support=(nv if y==0 else rv)/valid,
            binary_majority_disagrees=(nv>rv if y==1 else rv>nv),binary_vote_tie=nv==rv)
        for kind,pred in predictions.items():
            r=pred[rid];assert int(r['true_class'])==y and int(r['fold'])==row['fold']
            row[kind+'_score']=float(r['review_score']);row[kind+'_wrong']=int(r['predicted_class'])!=y
        row['fhr_valid_fraction']=float(features['all34'][j,names.index('fhr_valid_fraction')])
        row['longest_fhr_gap_seconds']=float(features['all34'][j,names.index('fhr_longest_invalid_seconds')])
        row['error_type']='false_positive' if row['tabicl_wrong'] and y==0 else 'false_negative' if row['tabicl_wrong'] else 'correct'
        rows.append(row)
    def group(label,predicate):
        rr=[r for r in rows if predicate(r)];n=len(rr);errors=sum(r['tabicl_wrong'] for r in rr)
        return dict(group=label,n=n,errors=errors,error_rate=errors/n if n else None,accuracy=1-errors/n if n else None,
            normal_n=sum(r['true_class']==0 for r in rr),review_n=sum(r['true_class']==1 for r in rr))
    tables={
        'original_class':[group(n,lambda r,i=i:r['original_class']==i) for i,n in enumerate(['정상','의심','병적'])],
        'binary_support':[group(n,lambda r,lo=lo,hi=hi:lo<=r['binary_label_support']<hi) for n,lo,hi in [('라벨 지지 < 2/3',0,2/3),('2/3 ≤ 지지 < 0.8',2/3,.8),('지지 ≥ 0.8',.8,1.01)]],
        'quality':[group(n,lambda r,lo=lo,hi=hi:lo<=r['fhr_valid_fraction']<hi) for n,lo,hi in [('유효 FHR < 80%',0,.8),('80% ≤ 유효 FHR < 90%',.8,.9),('유효 FHR ≥ 90%',.9,1.01)]],
        'gap':[group(n,lambda r,lo=lo,hi=hi:lo<=r['longest_fhr_gap_seconds']<hi) for n,lo,hi in [('최장 결측 < 60초',0,60),('60초 ≤ 최장 결측 < 180초',60,180),('최장 결측 ≥ 180초',180,10000)]],
        'support_by_class':[group(f'{name} / 지지 {"≥ 80%" if high else "< 80%"}',lambda r,i=i,high=high:r['original_class']==i and (r['binary_label_support']>=.8)==high) for i,name in enumerate(['정상','의심','병적']) for high in [False,True]],
        'quality_by_class':[group(f'{name} / {qname}',lambda r,i=i,low=low:r['original_class']==i and (r['fhr_valid_fraction']<.8)==low) for i,name in enumerate(['정상','의심','병적']) for low,qname in [(True,'유효 < 80%'),(False,'유효 ≥ 80%')]],
        'support_quality':[group(f'지지 {"≥ 0.8" if strong else "< 0.8"} / 유효 {"≥ 80%" if good else "< 80%"}',lambda r,strong=strong,good=good:(r['binary_label_support']>=.8)==strong and (r['fhr_valid_fraction']>=.8)==good) for strong in [False,True] for good in [False,True]],
        'label_policy':[group('이진 다수결과 현 라벨 충돌',lambda r:r['binary_majority_disagrees']),group('이진 투표 동률',lambda r:r['binary_vote_tie'])]
    }
    error_sets={k:{r['record_id'] for r in rows if r[k+'_wrong']} for k in predictions}
    overlap={k:dict(total_errors=len(s),shared_tabicl_errors=len(s&error_sets['tabicl']),tabicl_errors_corrected=len(error_sets['tabicl']-s),other_errors_tabicl_correct=len(s-error_sets['tabicl'])) for k,s in error_sets.items() if k!='tabicl'}
    overlap['all_three_wrong']=len(set.intersection(*error_sets.values()))
    overlap['tabicl_wrong_both_others_correct']=len(error_sets['tabicl']-error_sets['xgboost']-error_sets['ensemble'])
    result=dict(n=468,errors=len(error_sets['tabicl']),tables=tables,model_overlap=overlap,
        exploratory_only=True,no_training=True,no_label_changes=True,no_record_exclusions=True,
        sources={str(p):sha256(p) for p in [*paths.values(),ROOT.parent/'ExpertAnnCTU-UHB-CTG_20150203.csv',ROOT/'artifacts/step2_plurality/dataset.npz']})
    write_json(OUT/'analysis.json',result);write_csv(OUT/'all_records.csv',rows)
    errors=sorted([r for r in rows if r['tabicl_wrong']],key=lambda r:(r['binary_label_support'],r['fhr_valid_fraction']))
    write_csv(OUT/'errors_90.csv',errors)
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for ax,key,title in zip(axes,['original_class','binary_support','quality'],['원래 3분류별 오류','현재 이진 라벨에 대한 전문의 지지','FHR 신호 유효 비율별 오류']):
        t=tables[key];bars=ax.bar(range(len(t)),[r['error_rate']*100 for r in t],color=['#307e9c','#e2a24c','#648c75'])
        ax.bar_label(bars,labels=[f'{r["error_rate"]*100:.1f}%\n({r["errors"]}/{r["n"]}건)' for r in t],padding=4)
        ax.set(xticks=range(len(t)),xticklabels=[r['group'].replace(' / ','\n') for r in t],ylim=(0,100),ylabel='오류율 (%)',title=title)
        ax.tick_params(axis='x',labelsize=9)
    fig.suptitle('동일한 468건의 오답 분석 · 분모를 포함한 기술 통계 · 인과관계 아님',fontsize=16)
    fig.savefig(OUT/'error_groups.png',dpi=150);plt.close(fig)
    # Deterministic exemplars of different diagnostic categories, never model selection.
    selected=[]
    rules=[('라벨 지지가 가장 낮은 오답',lambda r:(r['binary_label_support'],r['record_id'])),
           ('FHR 유효 비율이 가장 낮은 오답',lambda r:(r['fhr_valid_fraction'],r['record_id'])),
           ('라벨 지지 ≥ 80%, FHR 유효 ≥ 90%에서도 틀린 예',lambda r:(-abs(r['tabicl_score']-.5),r['record_id']))]
    for k,(title,key) in enumerate(rules):
        candidates=[r for r in errors if r['record_id'] not in [s[1]['record_id'] for s in selected] and (k!=2 or (r['binary_label_support']>=.8 and r['fhr_valid_fraction']>=.9))]
        if candidates:selected.append((title,min(candidates,key=key)))
    fig,axes=plt.subplots(len(selected)*2,1,figsize=(15,3.4*len(selected)),layout='constrained',sharex=True)
    lookup={int(r):i for i,r in enumerate(data['record_ids'])};t=np.arange(7200)/240
    for k,(title,r) in enumerate(selected):
        sig=data['x'][lookup[r['record_id']]];fhr=np.where(sig[2]>0,sig[0]*50+140,np.nan);uc=np.where(sig[3]>0,sig[1]*100,np.nan)
        ax=axes[k*2];ax.plot(t,fhr,lw=.55,color='#236d8d');ax.set(ylim=(40,220),ylabel='FHR (bpm)',title=f"{title} · ID {r['record_id']} · 기준 라벨 {'정상' if r['true_class']==0 else '확인필요'} · 확인필요 점수 {r['tabicl_score']:.2f}\n정상/의심/병적 투표 {r['normal_votes']}/{r['suspicious_votes']}/{r['pathological_votes']} · FHR 유효 {r['fhr_valid_fraction']:.1%}")
        axes[k*2+1].plot(t,uc,lw=.55,color='#b17b35');axes[k*2+1].set(ylabel='UC (원자료 단위)',ylim=(0,110))
        for a in axes[k*2:k*2+2]:a.grid(alpha=.2)
    axes[-1].set_xlabel('모델에 입력한 30분 구간 내 시간 (분) · 결측 구간은 연결하지 않음')
    fig.savefig(OUT/'actual_error_examples.png',dpi=150);plt.close(fig)
    write_json(OUT/'example_selection.json',[dict(reason=title,**r) for title,r in selected])
    def table(rr):
        return '<table><tr><th>구분</th><th>전체 건수</th><th>오답</th><th>오류율</th></tr>'+''.join(f'<tr><td>{r["group"]}</td><td>{r["n"]}</td><td>{r["errors"]}</td><td>{r["error_rate"]:.1%}</td></tr>' if r['n'] else f'<tr><td>{r["group"]}</td><td>0</td><td>0</td><td>—</td></tr>' for r in rr)+'</table>'
    sections=''.join(f'<section><h2>{title}</h2>{table(tables[key])}</section>' for key,title in [('original_class','1. 원래 정상·의심·병적 분류'),('binary_support','2. 전문의가 현재 이진 라벨을 지지한 비율'),('quality','3. 신호 품질'),('gap','4. 가장 긴 연속 결측'),('support_by_class','분류별로 확인한 전문의 지지율'),('quality_by_class','5. 원래 분류를 나눠서 비교한 신호 품질'),('support_quality','6. 전문의 지지와 신호 품질을 함께 비교'),('label_policy','7. 라벨 집계 방식에 따른 불일치')])
    html=f'''<!doctype html><meta charset="utf-8"><title>CTG 오답 90건 분석</title><style>body{{max-width:1150px;margin:35px auto;padding:16px;font:16px/1.65 'Malgun Gothic',sans-serif;background:#f3f6fa;color:#1a3045}}section{{background:white;border-radius:12px;padding:20px;margin:18px 0}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #dce3eb}}img{{width:100%}}h1{{font-size:28px}}</style>
    <h1>CTG TabICLv2 · 오답 90건의 구체적 분석</h1><p>468건 전체를 유지한 고정 외부 5분할 예측의 사후 분석입니다. 추가 학습, 라벨 변경, 결측 보간, 기록 제외는 하지 않았습니다.</p>
    <p>전문의 원본 CSV의 step 2를 사용하고, 동일 전문의의 반복 평가는 기존과 같이 첫 평가만 사용했습니다. 정상·의심·병적 최다 득표로 기존 라벨을 재현한 뒤 의심과 병적을 합쳤습니다. 이진 라벨 지지율은 그 최종 라벨을 지지하는 유효 전문의 수 / 유효 전문의 전체 수입니다. 이 비율은 정답의 의학적 확실성이 아닙니다.</p>
    <section><h2>핵심 결과</h2><p><b>전문의 의견이 갈리는 기록에 오답이 집중됐습니다.</b> 현 이진 라벨 지지율 80% 미만인 253건에서 76건을 틀렸고, 지지율 80% 이상인 215건에서 14건을 틀렸습니다. 후자 정확도 93.5%는 사후 하위집단 수치이며 전체 정확도 80.8%를 대체하지 않습니다.</p>
    <p>이 경향은 정상만 비교해도 확인됩니다. 지지율 80% 미만 정상 130건에서는 43건을 틀렸고, 80% 이상 정상 60건에서는 2건을 틀렸습니다. 의심에서도 각각 118건 중 33건, 98건 중 7건을 틀렸습니다. 병적은 지지가 낮은 집단이 5건뿐이어서 같은 결론을 일반화하기 어렵습니다.</p>
    <p><b>기록 1149의 투표는 정상 4 / 의심 3 / 병적 2입니다.</b> 현재 3분류 최다 득표는 정상이나, 이진으로 합치면 확인필요 5 대 정상 4가 됩니다. 동일 구조의 기록 11건 중 8건에서 모델이 현 라벨과 다르게 예측했습니다. 이는 집계 방식 차이이며 원본 라벨 오류를 증명하지 않습니다. 자동으로 수정하지 않았습니다.</p>
    <p>결측만으로 설명되지는 않습니다. FHR 유효 비율 90% 이상에서도 233건 중 37건을 틀렸습니다. 예를 들어 기록 1446은 유효 98.6%, 정상/의심/병적 투표 1/1/7인데 세 비교 모델 모두 정상으로 예측했습니다. 이런 사례는 구간 정렬, 특징 추출과 파형의 시간적 관계를 우선 검토할 대상입니다.</p>
    <p><b>다음 순서:</b> 11건의 라벨 집계 충돌과 동률 2건을 교수님 검토 목록으로 준비하고, 전문의 지지 80% 이상인데 틀린 14건에서 구간·특징을 점검합니다. 학습 방식 개선 실험은 그 이후에 진행합니다. 애매한 기록을 제외해 전체 성능이 좋아졌다고 보고하지 않습니다.</p></section><img src="error_groups.png">{sections}
    <section><h2>8. 다른 모델과 오답 중복</h2><p>아래는 같은 기록·라벨·테스트 분할임을 대조한 결과입니다. 모델들의 오류가 다르다는 것은 결합 가능성을 시사하지만, 테스트 정답을 보고 맞는 모델을 고르는 것은 허용되는 성능 평가가 아닙니다.</p><pre>{json.dumps(overlap,ensure_ascii=False,indent=2)}</pre></section>
    <section><h2>9. 실제 파형 예시</h2><p>모델 입력 배열을 원래 스케일로 역변환했습니다. 결측은 빈칸으로 표시했고 보간하지 않았습니다. 아래 그림은 위에서 명시한 규칙으로 고른 오답 사례이며 전체를 대표하는 무작위 표본은 아닙니다. 그래프만으로 임상 판정을 새로 내리지는 않았습니다.</p><img src="actual_error_examples.png"></section>
    <section><h2>해석 범위</h2><p>집단 크기와 정상·확인필요 비율이 다르므로 단순 오류율 차이를 인과관계로 해석하면 안 됩니다. 분류별 품질 표도 함께 확인해야 합니다. 현재 입력 필터 기준의 유효 신호는 장비 품질 보증 지표가 아닙니다. UC의 유효 표본 비율만으로 자궁수축 신호의 품질을 보장할 수도 없습니다. 이 데이터를 반복 분석했으므로 향후 개선도 내부 탐색 결과이며 독립 외부 검증이 필요합니다.</p>
    <p><a href="errors_90.csv">오답 90건 상세 CSV</a> · <a href="all_records.csv">전체 468건 CSV</a> · <a href="analysis.json">분석 수치와 원본 해시</a></p></section>'''
    (OUT/'REPORT.html').write_text(html,encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
