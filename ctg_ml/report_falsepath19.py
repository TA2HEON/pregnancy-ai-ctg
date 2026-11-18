import os,sys,json,re,shutil
import numpy as np
from scipy.stats import binomtest
from ctg.data import write_json,write_csv,sha256
from ctg.audited_features import engineered
from retest_falsepath19 import ROOT,OUT,PREV,read,scores,decision

LABELS=dict(baseline='기존 시간 특징 36개',strict_retention='기존 병적 개별 보존 · 주 평가',count_retention='병적 검출 수 보존 · 보조 평가',context46_boundary='맥락 특징 46개 경계',specialist36_boundary='의심/병적 전담 36개',specialist46_boundary='의심/병적 전담 46개')

def plots():
    os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    ar=read(OUT/'target19_audit.csv');d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');raw=np.load(PREV/'raw_windows.npz');lookup={int(r):i for i,r in enumerate(d['record_ids'])};folder=OUT/'plots';folder.mkdir(exist_ok=True)
    for rid,r in ar.items():
        i=lookup[rid];x=d['x'][i];_,_,v=engineered(x);t=np.arange(7200)/240;ts=np.arange(1800)/60
        fig,ax=plt.subplots(3,1,figsize=(13,8),layout='constrained',gridspec_kw={'height_ratios':[2,1,1]})
        ax[0].plot(t,np.where(x[2]>.5,raw['raw'][i,:,0],np.nan),lw=.65,color='#1d6481',label='원본 유효 FHR');ax[0].plot(ts,v['ref'],color='#b77c00',lw=1,label='연구용 국소 참조값')
        for a,b in v['episodes']:ax[0].axvspan(a/60,b/60,color='#d35c50',alpha=.15)
        ax[1].plot(t,np.where(x[3]>.5,raw['raw'][i,:,1],np.nan),lw=.65,color='#397046')
        ax[2].plot(ts,v['residual'],lw=.65,color='#774e88');ax[2].axhline(0,color='grey',lw=.5)
        ax[0].set(ylabel='FHR (bpm)',ylim=(40,220));ax[1].set(ylabel='UC');ax[2].set(ylabel='추세 제거 잔차',xlabel='모델 입력 시작부터 시간 (분)');ax[0].legend(loc='upper right',fontsize=8)
        for aa in ax:aa.set_xlim(0,30);aa.grid(alpha=.15)
        fig.suptitle(f'CTU {rid} · 기존 의심→병적 오탐 · 전문가 N/S/P={r["normal_votes"]}/{r["suspicious_votes"]}/{r["pathological_votes"]}\n원본 {float(r["start_min"]):.2f}–{float(r["end_min"]):.2f}분 · 음영은 연구용 감속 후보, 임상 판독 아님')
        fig.savefig(folder/f'{rid}.png',dpi=115);plt.close(fig)
    print('19 waveform plots saved.')

def report():
    results=json.loads((OUT/'results.json').read_text(encoding='utf-8'));protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));selection=json.loads((OUT/'selection_lock.json').read_text(encoding='utf-8'));train=json.loads((OUT/'training_audit.json').read_text(encoding='utf-8'));groups=json.loads((OUT/'group_summary.json').read_text(encoding='utf-8'));assert train['passed']
    a=np.load(OUT/'features.npz');ids=a['record_ids'];y=a['y'];lookup={int(r):i for i,r in enumerate(ids)};ss=np.load(OUT/'outer_scores.npz');base=ss['baseline'];old=base.argmax(1);preds={n:read(OUT/f'{n}_predictions.csv') for n in results};paired={}
    for name,rr in preds.items():
        assert set(rr)==set(map(int,ids));p=np.array([int(rr[int(r)]['predicted_class']) for r in ids]);assert scores(y,p)=={k:results[name][k] for k in scores(y,p)}
        assert np.array_equal(p==0,old==0)
        better=int(sum((old!=y)&(p==y)));worse=int(sum((old==y)&(p!=y)));paired[name]=dict(new_correct=better,new_wrong=worse,exact_mcnemar_p=float(binomtest(better,better+worse,.5).pvalue) if better+worse else 1.)
    # Independently replay every inner constraint and locked outer decision.
    for k,plan in enumerate(protocol['outer_ids'],1):
        inner=np.load(OUT/f'fold_{k}'/'inner_oof.npz');dev=np.array([lookup[int(r)] for r in inner['record_ids']]);te=np.array([lookup[r] for r in plan['test']]);choice=selection['choices'][k-1];ip=inner['base'].argmax(1)
        ssin={n:inner[n] for n in ['base26','events38','combined48','context46','specialist36','specialist46']};strict=decision(inner['base'],ssin,choice['strict']);assert np.all(strict[(y[dev]==2)&(ip==2)]==2)
        for track,key in [('strict_retention','strict'),('count_retention','count')]:
            p=decision(base[te],{n:ss[n][te] for n in ssin},choice[key]);assert p.tolist()==[int(preds[track][int(r)]['predicted_class']) for r in ids[te]]
    r=results['strict_retention'];b=results['baseline'];meets=(r['path_fp']<b['path_fp'] and r['original30_path_lost']==0 and r['path_tp']>=b['path_tp'])
    judgment='이번 주 평가에서 기존 병적 30건을 모두 유지하면서 오탐을 줄였습니다.' if meets else '이번 주 평가는 병적 개별 보존과 오탐 감소라는 두 조건을 동시에 충족하지 못했습니다. 기존 모델을 교체할 근거가 부족합니다.'
    table=''.join(f'<tr><td>{LABELS[n]}</td><td>{z["correct"]}/468 ({z["accuracy"]:.2%})</td><td>{z["macro_f1"]:.3f}</td><td>{z["path_tp"]}/62</td><td>{z["path_fp"]}</td><td>{z["original30_path_lost"]}</td><td>{z["original19_corrected"]}/19</td></tr>' for n,z in results.items())
    rows=read(OUT/'record_audit.csv');cases=[];details=[];cl=['정상','의심','병적']
    for rid in protocol['target_ids']:
        arow=rows[rid];case=dict(record_id=rid,**{k:arow[k] for k in ['normal_votes','suspicious_votes','pathological_votes','fhr_valid_fraction','v2_event_max_seconds','recovery_median_observed_seconds']},**{n:int(preds[n][rid]['predicted_class']) for n in results});cases.append(case)
        changes=' / '.join(LABELS[n]+': '+cl[int(preds[n][rid]['predicted_class'])] for n in results)
        details.append(f'<details><summary>CTU {rid} · 주 평가 {cl[int(preds["strict_retention"][rid]["predicted_class"])]} · 전문가 N/S/P {arow["normal_votes"]}/{arow["suspicious_votes"]}/{arow["pathological_votes"]}</summary><p>{changes}</p><p>유효율 {float(arow["fhr_valid_fraction"]):.1%}, 연구용 최장 감속 {float(arow["v2_event_max_seconds"]):.0f}초, 관찰된 회복 시간 중앙값 {arow["recovery_median_observed_seconds"]}초. 개별 전문가의 실제 판독 근거는 제공되지 않아 이 값으로 역추정할 수 없습니다.</p><img loading="lazy" src="plots/{rid}.png"></details>')
    write_csv(OUT/'target19_before_after.csv',cases)
    change_rows=[]
    for rid,t in zip(ids,y):
        rid=int(rid)
        if int(preds['strict_retention'][rid]['predicted_class'])!=int(preds['baseline'][rid]['predicted_class']):change_rows.append(dict(record_id=rid,true_class=int(t),old=int(preds['baseline'][rid]['predicted_class']),new=int(preds['strict_retention'][rid]['predicted_class'])))
    if change_rows:write_csv(OUT/'primary_changed_cases.csv',change_rows)
    links=['results.json','target19_before_after.csv','target19_audit.csv','group_summary.json','protocol.json','selection_lock.json','training_audit.json']
    if change_rows:links.append('primary_changed_cases.csv')
    html=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>CTU 의심→병적 오탐 19건 재평가</title><style>body{{font-family:Malgun Gothic,sans-serif;max-width:1250px;margin:35px auto;padding:0 20px;color:#253746;line-height:1.75}}h1,h2{{color:#15516c}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border:1px solid #d4dfe5;padding:10px;text-align:left}}th{{background:#eff5f8}}section,details{{border:1px solid #d4dfe5;padding:18px;margin:18px 0;border-radius:8px}}summary{{font-weight:bold;cursor:pointer}}img{{max-width:100%}}.note{{background:#fff4dc;padding:14px}}</style><h1>CTU 의심→병적 오탐 19건: 분석과 GPU 재평가</h1><p>2026-10-27 · 기존 temporal36 기준 · 468건 유지 · 같은 외부 5분할/내부 3분할</p><section><h2>결론</h2><p><strong>{judgment}</strong></p><p>주 평가 병적 검출 {b['path_tp']}→{r['path_tp']}건, 병적 오탐 {b['path_fp']}→{r['path_fp']}건, 기존 검출 30건 중 새 누락 {r['original30_path_lost']}건. 기존 오탐 19건 중 {r['original19_corrected']}건을 의심으로 되돌렸고 다른 기록에서 새 오탐 {r['new_path_fp']}건이 생겼습니다.</p><table><tr><th>방법</th><th>3분류 정확도</th><th>Macro-F1</th><th>병적 검출</th><th>병적 오탐</th><th>기존 병적 새 누락</th><th>19건 오탐 수정</th></tr>{table}</table><p class="note">병적 검출 수가 같아도 기존 병적을 놓치고 다른 병적을 찾은 것일 수 있습니다. ‘기존 병적 새 누락’을 별도로 보고합니다. 내부 검증에서 충족한 보존 조건은 최종 평가에서 보장되지 않습니다. 현재도 병적 62건 중 일부만 검출하며, ‘병적을 전혀 놓치지 않는다’는 의미가 아닙니다.</p></section><section><h2>19건의 특징</h2><p>오탐군과 병적 정답군의 추세 제거 변화 폭 중앙값은 6.90 vs 7.03, 낮은 변화 폭 분 비율은 33.33% vs 32.82%로 비슷합니다. 신호 유효율 중앙값도 95.88% vs 93.47%로 오탐군이 나쁘지 않습니다. 신호가 깨져서 생긴 오탐으로 일괄 설명할 수 없습니다.</p><p>차이는 연구용 감속 지속·회복 측면에 있습니다. 최장 감속 중앙값은 51 vs 68초, 낮은 심박의 최장 연속 구간은 49 vs 72.5초, 관찰된 회복 시간 중앙값은 20 vs 33초였습니다. 분포가 겹치므로 이를 단일 임상 판단 기준으로 사용할 수는 없습니다. 이 값들은 자체 알고리즘으로 계산한 연구용 근사치입니다.</p><p>19건 중 2건(1192, 1288)은 병적 투표가 0표입니다. 따라서 전문가 의견이 애매해서 생긴 오답만은 아닙니다. 라벨은 원래의 3분류 다수결을 그대로 유지했습니다.</p></section><section><h2>시험한 개선</h2><ol><li>36개 특징에 감속 밖 변동성, 감속의 깊이×지속시간, 회복, 5분 내 집중도 등 맥락 특징 10개를 추가했습니다.</li><li>전체 3분류 모델 외에 의심/병적 학습 사례만 사용한 전담 모델을 만들었습니다. 해당 분할의 훈련 기록만 사용했습니다.</li><li>기존 모델의 정상 판정은 유지하고 의심/병적 경계만 조정했습니다. 혼합과 보수적 재검토 규칙을 내부 검증에서 비교했습니다.</li><li>주 선택은 내부 검증에서 기존에 맞힌 병적 개개인을 모두 유지하는 후보 중 오탐 최소화를 목표로 했습니다. 보조 선택은 병적 검출 수만 유지했습니다. 기준 모델을 후보에 포함해 개선 후보가 없으면 되돌아가도록 했습니다.</li></ol><p>총 {len(protocol['candidates'])}개 판단 규칙을 내부 검증에서 비교했습니다. 새 모델 문맥 학습은 내부 45회 + 최종 15회, 전부 GPU {train['gpu']}. 고정 사전학습 TabICL이며 경사 미세조정은 아닙니다. 최종 15개 모델을 저장 후 재로드해 차이 {train['final_reload_delta']:.2g}를 확인했습니다. 모든 외부 선택을 새 외부 예측 전에 잠갔습니다.</p><p>정상/확인필요 이진 점수는 기존 temporal36 점수를 그대로 보존했습니다. 따라서 이진 정확도 86.05%는 그대로이며 이번 개선의 성과로 다시 주장하지 않습니다. 3분류 정상 게이트(argmax)와 이진 0.5 기준은 서로 다른 규칙입니다.</p></section><section><h2>제한과 재현 파일</h2><p>이전 CTU 오답을 보고 설계한 탐색 실험입니다. 반복 탐색에 따른 낙관성을 배제하지 못하며, 새 특징의 임상적 타당성이나 개별 전문가의 판독 이유를 입증한 것은 아닙니다. 원래 모델은 교체하지 않았습니다. 19건만으로 성능을 고르지 않고 전체 468건의 오탐과 병적 누락을 평가했습니다.</p><p>{' · '.join('<a href="'+n+'">'+n+'</a>' for n in links)}</p></section><h2>19건별 파형·투표·전후 예측</h2>{''.join(details)}</html>'''
    (OUT/'REPORT.html').write_text(html,encoding='utf-8')
    for link in re.findall(r'(?:href|src)="([^"]+)"',html):assert (OUT/link).is_file(),link
    snapshot=OUT/'code';snapshot.mkdir(exist_ok=True)
    for p in [ROOT/'retest_falsepath19.py',ROOT/'report_falsepath19.py',ROOT/'ctg/context_features.py']:shutil.copy2(p,snapshot/p.name)
    write_json(OUT/'report_audit.json',dict(passed=True,all_metrics_recounted=True,inner_constraints_replayed=True,outer_selections_replayed=True,all19_plots_exist=True,all_links_exist=True,paired=paired,primary_meets_requested_conditions=meets,report_sha256=sha256(OUT/'REPORT.html')))
    print(json.dumps(dict(primary_meets_requested_conditions=meets,primary=results['strict_retention'],paired=paired),indent=2))
if __name__=='__main__':
    if '--plots' in sys.argv:plots()
    else:report()
