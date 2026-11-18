import os,csv,json,sys,re
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix,f1_score
from ctg.data import write_json,write_csv,sha256
from ctg.audited_features import clean_isolated,engineered
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/path33_audit_20261027'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return {int(r['record_id']):r for r in csv.DictReader(f)}
def plots():
    os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    a=np.load(OUT/'raw_windows.npz');d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');lookup={int(r):i for i,r in enumerate(a['record_ids'])};rows=read(OUT/'target33_audit.csv');folder=OUT/'plots';folder.mkdir(exist_ok=True);events=[]
    for rid,row in rows.items():
        i=lookup[rid];x=d['x'][i];raw=a['raw'][i];clean,removed=clean_isolated(x);_,_,detail=engineered(x);t=np.arange(7200)/240;ts=np.arange(1800)/60
        f=np.where(x[2]>.5,raw[:,0],np.nan);u=np.where(x[3]>.5,raw[:,1],np.nan)
        fig,axs=plt.subplots(3,1,figsize=(13,8),layout='constrained',gridspec_kw={'height_ratios':[2,1,2]})
        axs[0].plot(t,f,lw=.55,color='#245d85',label='원본 유효 FHR');axs[0].plot(ts,detail['ref'],color='#b57c00',lw=1,label='새 국소 참조값 (임상 기저선 아님)')
        axs[1].plot(t,u,lw=.6,color='#426d42');axs[1].set(ylabel='UC',xlim=(0,30))
        if detail['episodes']:chosen=max(detail['episodes'],key=lambda ab:ab[1]-ab[0]);center=(chosen[0]+chosen[1])/2
        elif removed.any():center=float(np.flatnonzero(removed)[0]/4)
        else:center=900.
        lo=max(0,min(1500,center-150));hi=lo+300
        axs[2].plot(t,f,lw=.7,color='#245d85');axs[2].plot(ts,detail['ref'],color='#b57c00',lw=1)
        for start,end in detail['episodes']:
            for ax in [axs[0],axs[2]]:ax.axvspan(start/60,end/60,color='#d74a3b',alpha=.14)
            events.append(dict(record_id=rid,start_seconds=start,end_seconds=end,duration_seconds=end-start,maximum_deficit=float(np.max(detail['ref'][start:end]-detail['f'][start:end]))))
        for ax in [axs[0],axs[2]]:
            ax.scatter(t[removed],raw[removed,0],s=8,c='purple',label='짧은 튐 후보');ax.set(ylabel='FHR (bpm)',ylim=(40,220));ax.grid(alpha=.2)
        axs[0].set(xlim=(0,30));axs[0].legend(loc='upper right',fontsize=8);axs[2].set(xlim=(lo/60,hi/60),xlabel='모델 입력 시작부터 시간 (분)',title='5분 확대 · 붉은 음영은 연구용 감속 후보, 판독 정답 아님')
        fig.suptitle(f'CTU {rid} · 병적 → 의심 · 전문가 N/S/P={row["normal_votes"]}/{row["suspicious_votes"]}/{row["pathological_votes"]}\n원본 {float(row["start_min"]):.2f}–{float(row["end_min"]):.2f}분 · 유효율 {float(row["fhr_valid_fraction"]):.1%}')
        fig.savefig(folder/f'{rid}.png',dpi=115);plt.close(fig)
    write_csv(OUT/'target33_event_intervals.csv',events);print('33 original waveform plots and candidate event intervals saved.')

def report():
    audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));results=json.loads((OUT/'results.json').read_text(encoding='utf-8'));train=json.loads((OUT/'training_audit.json').read_text(encoding='utf-8'));assert train['passed']
    features=read(OUT/'engineered_features.csv');ar=read(OUT/'all_record_audit.csv');a=np.load(OUT/'features.npz');ids=a['record_ids'];y=a['y'];by=a['binary_y'];lookup={int(r):i for i,r in enumerate(ids)}
    predictions={n:read(OUT/f'{n}_predictions.csv') for n in results};old=np.array([int(predictions['base26'][int(r)]['predicted_class']) for r in ids]);paired={};foldrows=[]
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));selection=json.loads((OUT/'selection_lock.json').read_text(encoding='utf-8'))
    for name,result in results.items():
        rr=predictions[name];assert set(rr)==set(map(int,ids));p=np.array([int(rr[int(r)]['predicted_class']) for r in ids]);pp=np.array([[float(rr[int(r)][n]) for n in ['p_normal','p_suspicious','p_pathological']] for r in ids]);ok=by>=0
        assert confusion_matrix(y,p).tolist()==result['three_class']['confusion_matrix'];assert abs(f1_score(y,p,average='macro')-result['three_class']['macro_f1'])<1e-12;assert sum((pp[ok,1:].sum(1)>=.5)==by[ok])==result['binary']['correct']
        better=int(sum((old!=y)&(p==y)));worse=int(sum((old==y)&(p!=y)));paired[name]=dict(new_correct=better,new_wrong=worse,exact_mcnemar_p=float(binomtest(better,better+worse,.5).pvalue) if better+worse else 1.)
        for k,plan in enumerate(protocol['outer_ids'],1):
            m=np.isin(ids,plan['test']);foldrows.append(dict(variant=name,fold=k,accuracy=float(np.mean(p[m]==y[m])),macro_f1=float(f1_score(y[m],p[m],labels=[0,1,2],average='macro')),pathological_correct=int(sum((y[m]==2)&(p[m]==2))),pathological_n=int(sum(y[m]==2))))
    write_csv(OUT/'fold_metrics.csv',foldrows)
    summary={}
    for group in ['path_to_suspicious','path_correct','path_to_normal']:
        rr=[r for r in ids if ar[int(r)]['group']==group];summary[group]={}
        for k in ['isolated_removed_samples','residual_minute_range_median','residual_minute_low_fraction','v2_event_seconds','v2_event_max_seconds','v2_reference_coverage','v2_first5_event_seconds']:
            v=np.array([float(features[int(r)][k]) for r in rr]);summary[group][k]=dict(median=float(np.nanmedian(v)),nonzero=int(sum(v>0)))
    write_json(OUT/'feature_group_summary.json',summary)
    labels=dict(base26='기존 26개 · 재현 대조군',clean26='짧은 튐 마스킹만',temporal36='시간·변동성 10개 추가',events38='감속·회복 12개 추가',combined48='마스킹 + 두 특징군',inner_selected='내부 검증 선택 · 주 평가')
    table=''.join(f'<tr><td>{labels[n]}</td><td>{r["three_class"]["correct"]}/468 ({r["three_class"]["accuracy"]:.2%})</td><td>{r["three_class"]["macro_f1"]:.3f}</td><td>{r["three_class"]["confusion_matrix"][2][2]}/62 ({r["three_class"]["recall"][2]:.2%})</td><td>{r["three_class"]["precision"][2]:.2%}</td><td>{r["binary"]["accuracy"]:.2%}</td><td>{r["original33_predictions"]["pathological"]}/33</td></tr>' for n,r in results.items())
    case_rows=[];sections=[];names=['정상','의심','병적']
    for rid in audit['target_ids']:
        r=ar[rid];f=features[rid];pr=predictions['inner_selected'][rid]
        case=dict(record_id=rid,start_min=float(r['start_min']),end_min=float(r['end_min']),boundary_source=r['boundary_source'],fhr_valid_fraction=float(r['fhr_valid_fraction']),path_support=float(r['path_support']),isolated_removed_samples=int(f['isolated_removed_samples']),original_prediction=1,**{n:int(predictions[n][rid]['predicted_class']) for n in results if n!='base26'})
        case_rows.append(case)
        case_table=''.join(f'<tr><td>{labels[n]}</td><td>{names[int(predictions[n][rid]["predicted_class"])]}</td><td>{float(predictions[n][rid]["p_pathological"]):.1%}</td></tr>' for n in results)
        sections.append(f'<details><summary>CTU {rid} · 주 평가 {names[int(pr["predicted_class"])]} · 유효율 {float(r["fhr_valid_fraction"]):.1%} · 병적 지지 {r["pathological_votes"]}/{int(r["normal_votes"])+int(r["suspicious_votes"])+int(r["pathological_votes"])}</summary><p>원본 구간 {float(r["start_min"]):.2f}–{float(r["end_min"]):.2f}분 / 경계 {r["boundary_source"]}. 최장 결측 {float(r["longest_invalid_seconds"]):.2f}초. 마스킹 후보 {int(f["isolated_removed_samples"])}샘플. 새 감속 후보 총 {float(f["v2_event_seconds"]):.0f}초, 최장 {float(f["v2_event_max_seconds"]):.0f}초. 이것은 전문가의 판독 근거를 복원한 것이 아니라 계산된 파형 특징입니다.</p><img loading="lazy" src="plots/{rid}.png"><table><tr><th>방법</th><th>예측</th><th>병적 확률</th></tr>{case_table}</table></details>')
    write_csv(OUT/'target33_before_after.csv',case_rows)
    main=results['inner_selected'];base=results['base26'];gain=main['three_class']['correct']-base['three_class']['correct'];best=max(results,key=lambda n:results[n]['three_class']['macro_f1'])
    html=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>CTU 병적→의심 33건 감사 및 재평가</title><style>body{{font-family:Malgun Gothic,sans-serif;max-width:1250px;margin:35px auto;padding:0 20px;color:#243546;line-height:1.75}}h1,h2{{color:#164d65}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;border:1px solid #d6dfe5;text-align:left}}th{{background:#edf3f6}}section,details{{padding:18px;border:1px solid #d6dfe5;border-radius:8px;margin:15px 0}}summary{{cursor:pointer;font-weight:bold}}img{{max-width:100%}}.note{{background:#fff5df;padding:15px}}</style><h1>CTU 병적→의심 33건: 입력 감사와 GPU 재평가</h1><p>2026-10-27 · CTU 468건만 사용 · 33건을 제외하거나 정답을 바꾸지 않음 · 동일 5분할</p><section><h2>결과</h2><p>미리 정한 주 평가인 내부 검증 선택은 기존 대비 3분류 정답 {gain:+d}건, Macro-F1 {main['three_class']['macro_f1']-base['three_class']['macro_f1']:+.3f}입니다. 기존 33건 중 병적으로 바뀐 것은 {main['original33_predictions']['pathological']}건, 정상으로 바뀐 것은 {main['original33_predictions']['normal']}건입니다. 전체 데이터에서 새로 맞힌 {paired['inner_selected']['new_correct']}건과 새로 틀린 {paired['inner_selected']['new_wrong']}건을 함께 계산했습니다.</p><table><tr><th>방법</th><th>3분류 정확도</th><th>Macro-F1</th><th>병적 재현율</th><th>병적 정밀도</th><th>이진 정확도</th><th>기존 33건 회복</th></tr>{table}</table><p class="note">관찰상 Macro-F1 최고는 {labels[best]}입니다. 여러 결과를 본 뒤의 순위이며 독립 검증된 승자를 뜻하지 않습니다. 정확도 차이의 주 평가 대응 exact McNemar p={paired['inner_selected']['exact_mcnemar_p']:.3f}. 같은 CTU 데이터의 오답을 보고 특징을 설계했으므로 탐색적 결과입니다.</p></section><section><h2>입력 구간·전처리 감사</h2><ul><li>468건 원본을 ZIP에서 다시 읽어 단위 변환·30분 구간 추출·마스킹을 재현했습니다. 입력 배열 및 26개 특징이 모두 정확히 일치했습니다.</li><li>Step2는 분만 1기 마지막 30분이라는 공개 절차와 일치합니다. 다만 개별 판독의 실제 화면 시작·끝 타임스탬프가 없으므로 임상적 정렬을 독립 확정할 수 없습니다. 33건 중 2002·2023은 2기 경계가 -1이어서 기록 끝 기준 관례를 사용합니다. 임의로 구간을 이동하지 않았습니다.</li><li>기존 처리에 보간·평활화가 없습니다. 결측을 채우면서 생긴 왜곡은 해당하지 않습니다.</li><li>33건 신호 유효율 중앙값 91.97%, 병적을 맞힌 24건은 89.10%. 최장 결측 중앙값은 각각 25.25초와 101.50초. 오답군의 품질이 일괄적으로 더 나쁘지 않습니다.</li><li>33건 모두 26개 특징이 유한값이었습니다. 전문가 병적 지지 중앙값은 66.67%, 병적 정답군은 69.05%. 신호 품질 또는 의견 불일치 하나로 전체 원인을 설명할 수 없습니다.</li></ul></section><section><h2>구현에서 확인한 한계와 변경</h2><p>기존 전체 구간 통계는 시간적 지속·회복을 직접 표현하지 않습니다. 기존 확장 감속 특징은 앞 5분에 참조값이 없으며, 4개 중 1개 샘플만 빠져도 1초를 버립니다. 이 확장 특징은 기존 26개 모델에 포함되지 않았으므로 33건 오답의 직접적 버그로 주장하지 않습니다.</p><ul><li>짧은 튐: 안정적인 양옆 값으로 돌아오는 2초 이하의 25bpm 초과 이탈만 마스킹. 지속되는 저하를 삭제하지 않으며 보간하지 않습니다.</li><li>시간 특징: 21초 국소 중앙값으로 느린 변화를 제거한 뒤 분 단위 변화 폭, 낮은 변화 폭의 지속, 낮거나 높은 심박의 연속 길이를 추가합니다. 임상 STV 측정이 아닙니다.</li><li>감속 특징: 1초 중 최소 2개 유효 샘플만 평균하고, 30분 내부의 중심 5분 상위 사분위 참조값으로 앞부분도 계산합니다. 결측은 감속 연결을 끊습니다. 참조값은 검증된 임상 기저선이 아닙니다.</li><li>새 감속 방식은 끝난 30분 구간의 후향적 특징입니다. 구간 밖 미래를 사용하지 않지만 각 시점보다 뒤의 구간 내 자료를 사용하므로 즉시 실시간 탐지기로 간주하지 않습니다.</li></ul><p>단독 효과를 구분하기 위해 기존26 / 튐만 / 시간만 / 감속만 / 결합의 다섯 조건을 고정했습니다. 새 특징 수치는 판독 근거나 임상적 병적 기준을 확정하지 않습니다.</p></section><section><h2>재현·평가 방법</h2><p>GPU {train['gpu']}. 내부 3분할 × 외부 5분할 × 5조건 = 75회 문맥 학습, 최종 25회 학습 및 저장 모델 재로드 검증. 사전학습 가중치가 고정된 TabICL이며 경사 기반 미세조정은 아닙니다. 외부 테스트 예측 전 다섯 분할의 선택을 모두 잠갔습니다. 기존 대조군 확률 최대 차이 {train['baseline_probability_delta']:.2g}, 저장 재로드 차이 {train['reload_delta']:.2g}. 네트워크 전송 없음. 병적 가중치/임계값 변경 없음. 이진 평가는 전문가 직접 이진 다수결 동률 2건을 제외한 466건입니다.</p><p>분할별 선택: {', '.join(str(c['fold'])+'번 '+c['chosen'] for c in selection['choices'])}.</p><p><a href="results.json">전체 지표</a> · <a href="target33_before_after.csv">33건 전후 비교</a> · <a href="target33_audit.csv">33건 원본 감사</a> · <a href="target33_event_intervals.csv">감속 후보 시간 구간</a> · <a href="protocol.json">실험 설정</a> · <a href="fold_metrics.csv">분할별 결과</a> · <a href="feature_group_summary.json">특징군 비교</a> · <a href="training_audit.json">GPU 검증</a></p></section><h2>33건별 원본 파형·구간·전후 예측</h2>{''.join(sections)}<section><h2>구간 정의의 원자료</h2><p><a href="https://people.ciirc.cvut.cz/~spilkjir/files/spilka_dissertation.pdf">데이터 저자의 판독 절차 설명, Section 6.1</a> · <a href="https://github.com/jirispilka/CTG-database-2014">데이터 저자의 헤더 설명: Pos. II.st.는 샘플 위치, -1은 2기 없음</a></p></section></html>'''
    (OUT/'REPORT.html').write_text(html,encoding='utf-8')
    for link in re.findall(r'(?:href|src)="([^"]+)"',html):
        if not link.startswith('http'):assert (OUT/link).is_file(),link
    write_json(OUT/'report_audit.json',dict(passed=True,all_metrics_recounted=True,all33_plots_exist=True,all_links_exist=True,paired=paired,report_sha256=sha256(OUT/'REPORT.html')))
    print(json.dumps(dict(paired=paired,feature_summary=summary),indent=2))
if __name__=='__main__':
    if '--plots' in sys.argv:plots()
    else:report()
