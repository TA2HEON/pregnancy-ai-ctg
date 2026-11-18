import os,json,re,shutil,csv
import numpy as np
from test_alternative_guards import ROOT,OUT,FEATURES,SOURCE,MODELS,TRACKS,decide,scores
from ctg.data import write_json,write_csv,sha256
LABELS=dict(baseline='기존36',xgb_pair_fixed='XGBoost · 고정 0.1',cat_pair_fixed='CatBoost · 고정 0.1',gaussian_pair_fixed='분포 거리 · 고정 0.1',xgb_pair_protected='XGBoost · 병적 보호',cat_pair_protected='CatBoost · 병적 보호',gaussian_pair_protected='분포 거리 · 병적 보호',protected_two_of_three='2개 이상 동의 + 병적 보호 (주 평가)',protected_all_three='3개 모두 동의 + 병적 보호')

def main():
    audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));assert audit['passed'];results=json.loads((OUT/'results.json').read_text(encoding='utf-8'));protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));locks=json.loads((OUT/'selection_lock.json').read_text(encoding='utf-8'))['selections'];a=np.load(FEATURES);ids=a['record_ids'];y=a['y'];lookup={int(r):i for i,r in enumerate(ids)};rows=[];case_rows=[];thresholdrows=[];foldrows=[]
    for rep,z in enumerate(results,1):
        root=OUT/f'repeat_{rep:02d}';ar=np.load(root/'outer_scores.npz');np.testing.assert_array_equal(ar['record_ids'],ids);base=ar['baseline'].argmax(1);preds={n:np.full(468,-1) for n in TRACKS}
        for fd in protocol['plans'][rep-1]['folds']:
            k=fd['fold'];te=np.array([lookup[r] for r in fd['test_ids']]);dev=np.array([lookup[r] for r in fd['train_ids']]);sel=next(t for t in locks if t['repeat']==rep and t['fold']==k);inner=np.load(root/f'fold_{k}'/'inner_scores.npz');np.testing.assert_array_equal(inner['record_ids'],ids[dev])
            assert not set(te)&set(dev)
            for model in MODELS:
                threshold=float(min(.1,.5*inner[model][y[dev]==2].min()));assert threshold==sel['thresholds'][model];assert np.all(inner[model][y[dev]==2]>=threshold)
                thresholdrows.append(dict(repeat=rep,fold=k,model=model,threshold=threshold,inner_path_min=sel['inner_path_score_min'][model]))
            for j,split in enumerate(sel['inner_folds'],1):
                tr=set(split['train_ids']);va=set(split['validation_ids']);assert not tr&va and tr|va==set(fd['train_ids'])
                for model in MODELS:
                    meta=json.loads((root/f'fold_{k}'/'inner'/f'{model}_{j}.json').read_text(encoding='utf-8'));trained=set(ids[meta['training_indices']].tolist());assert trained=={r for r in tr if y[lookup[r]]>0} and not trained&set(fd['test_ids'])
            pp=decide(base[te],{n:ar[n][te] for n in MODELS},sel['thresholds'])
            for n,p in pp.items():
                preds[n][te]=p;lost=int(sum((y[te]==2)&(base[te]==2)&(p==1)));fixed=int(sum((y[te]!=2)&(base[te]==2)&(p==1)));foldrows.append(dict(repeat=rep,fold=k,method=n,fp_reduced=fixed,additional_path_misses=lost,goal_met=fixed>0 and lost==0))
        for name,p in preds.items():
            recorded=z['methods'][name];s=scores(y,p);assert s=={k:recorded[k] for k in s};assert np.array_equal(p==0,base==0)
            rows.append(dict(repeat=rep,seed=z['seed'],method=name,**{k:recorded[k] for k in ['accuracy','macro_f1','path_tp','path_fp','fp_reduced','additional_path_misses','goal_met']},accuracy_difference=recorded['accuracy']-z['methods']['baseline']['accuracy']))
            for i in np.flatnonzero(p!=base):case_rows.append(dict(repeat=rep,method=name,record_id=int(ids[i]),true_class=int(y[i]),old=int(base[i]),new=int(p[i]),additional_path_miss=bool(y[i]==2)))
    write_csv(OUT/'repeat_comparison.csv',rows);write_csv(OUT/'fold_comparison.csv',foldrows);write_csv(OUT/'thresholds.csv',thresholdrows)
    if case_rows:write_csv(OUT/'changed_records.csv',case_rows)
    summary={}
    for name in TRACKS:
        rr=[r for r in rows if r['method']==name]
        summary[name]=dict(label=LABELS[name],goal_met_repeats=sum(r['goal_met'] for r in rr),repeats_with_extra_misses=sum(r['additional_path_misses']>0 for r in rr),repeats_with_fp_reduction=sum(r['fp_reduced']>0 for r in rr),total_fp_reduced=sum(r['fp_reduced'] for r in rr),total_additional_path_misses=sum(r['additional_path_misses'] for r in rr),mean={k:float(np.mean([r[k] for r in rr])) for k in ['accuracy','macro_f1','path_tp','path_fp','fp_reduced','additional_path_misses']},unique_lost_ids=sorted({r['record_id'] for r in case_rows if r['method']==name and r['additional_path_miss']}))
    primary=summary['protected_two_of_three'];consistent=[n for n,s in summary.items() if n!='baseline' and s['goal_met_repeats']==5];safe_observed=[n for n,s in summary.items() if n!='baseline' and s['total_additional_path_misses']==0 and s['total_fp_reduced']>0]
    write_json(OUT/'summary.json',dict(methods=summary,consistent_goal_methods=consistent,observed_zero_extra_miss_with_any_fp_gain=safe_observed,primary='protected_two_of_three',interpretation='Repeated same cohort; no independent-patient confidence claim. No method selected for deployment from these outer results.',existing_model_unchanged=True))
    os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False});names=TRACKS[1:];xx=np.arange(len(names));fig,ax=plt.subplots(figsize=(13,6),layout='constrained');ax.bar(xx-.18,[summary[n]['mean']['fp_reduced'] for n in names],.36,label='평균 오탐 감소',color='#328479');ax.bar(xx+.18,[summary[n]['mean']['additional_path_misses'] for n in names],.36,label='평균 병적 추가 누락',color='#c9584c');ax.set(xticks=xx,xticklabels=[LABELS[n].replace(' · ','\n').replace(' + ','\n') for n in names],ylabel='468건 평가당 기록 수',title='36개 특징 고정 · 다른 구조와 보수적 기준 · 5회 반복');ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(OUT/'comparison.png',dpi=130);plt.close(fig)
    table=''.join(f'<tr><td>{LABELS[n]}</td><td>{s["mean"]["accuracy"]:.2%}</td><td>{s["mean"]["path_tp"]:.1f}/62</td><td>{s["mean"]["path_fp"]:.1f}</td><td>{s["mean"]["fp_reduced"]:.1f}</td><td>{s["mean"]["additional_path_misses"]:.1f}</td><td>{s["goal_met_repeats"]}/5</td></tr>' for n,s in summary.items())
    repeat_table=''.join(f'<tr><td>{r["repeat"]} / {r["seed"]}</td><td>{r["fp_reduced"]}</td><td>{r["additional_path_misses"]}</td><td>{"충족" if r["goal_met"] else "미충족"}</td></tr>' for r in rows if r['method']=='protected_two_of_three')
    if consistent:conclusion='모든 반복에서 요구 조건을 충족한 후보: '+', '.join(LABELS[n] for n in consistent)+'. 다만 같은 CTU 코호트의 반복 탐색이므로 일반화 보장은 아닙니다.'
    elif safe_observed:conclusion='추가 병적 누락 없이 일부 오탐을 줄인 후보는 있지만, 다섯 반복 모두에서 개선한 방법은 없습니다: '+', '.join(LABELS[n] for n in safe_observed)+'.'
    else:conclusion='이번 대안들도 추가 병적 누락 없이 오탐을 줄이는 결과를 일관되게 보여주지 못했습니다. 기존36 모델을 유지합니다.'
    links=['summary.json','repeat_comparison.csv','fold_comparison.csv','thresholds.csv','all_predictions.csv','protocol.json','selection_lock.json','audit.json']
    if case_rows:links.append('changed_records.csv')
    html=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>CTU 36개 특징 대안 모델·병적 보호 재평가</title><style>body{{font-family:Malgun Gothic,sans-serif;max-width:1250px;margin:35px auto;padding:0 20px;color:#263848;line-height:1.75}}h1,h2{{color:#19516b}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border:1px solid #d3dfe5;padding:9px;text-align:left}}th{{background:#edf4f7}}section{{border:1px solid #d3dfe5;padding:18px;border-radius:8px;margin:18px 0}}img{{max-width:100%}}.note{{background:#fff4de;padding:14px}}</style><h1>36개 특징 유지: 다른 구조와 병적 보호 기준 재평가</h1><p>2026-10-27 · CTU 468건 · 5개 시드 × 5분할 · 새 GPU 학습 300회</p><section><h2>결론</h2><p><strong>{conclusion}</strong></p><p>미리 정한 주 평가 ‘병적 보호 기준 + 2개 이상 동의’는 5회 중 {primary['goal_met_repeats']}회에서 ‘오탐 감소·병적 추가 누락 0건’을 충족했습니다. 반복당 오탐 감소 평균 {primary['mean']['fp_reduced']:.1f}건, 병적 추가 누락 평균 {primary['mean']['additional_path_misses']:.1f}건입니다.</p><table><tr><th>방법</th><th>평균 정확도</th><th>평균 병적 검출</th><th>평균 병적 오탐</th><th>평균 오탐 감소</th><th>평균 추가 누락</th><th>요구 충족 반복</th></tr>{table}</table><img src="comparison.png"></section><section><h2>이번에 바꾼 것</h2><ul><li><strong>XGBoost 전담:</strong> 의심/병적 훈련 기록으로 GPU 이진 부스팅 모델을 학습했습니다. 깊이2, 300라운드로 고정했습니다.</li><li><strong>CatBoost 전담:</strong> 같은 36개 특징으로 다른 트리 학습 방식을 비교했습니다. GPU, 깊이3, 300회로 고정했습니다.</li><li><strong>분포 거리 모델:</strong> 의심군과 병적군의 특징 중심과 축소 공분산을 CUDA로 계산해 상대적 거리를 점수화했습니다. 임상 확률로 보정된 점수는 아닙니다.</li><li><strong>병적 보호 기준:</strong> 훈련 영역의 내부 3분할 예측에서 모든 병적 기록의 최저 점수를 찾고 그 절반과 0.1 중 작은 값을 기준으로 사용했습니다. 그보다 더 낮은 점수일 때만 병적→의심 하향을 허용했습니다.</li><li>개별 모델, 2개 이상 동의, 3개 모두 동의를 분리해 평가했습니다. 고정 0.1 기준은 보호 기준의 보수성 효과를 비교하기 위한 보조 실험입니다.</li></ul><p>‘병적 보호’는 내부 관찰에 기반한 경험적 기준이며 통계적 무누락 보장이 아닙니다. 테스트 결과를 보고 기준값을 높이거나 낮추지 않았습니다. 모델 점수들은 보정된 임상 확률로 해석하지 않습니다.</p></section><section><h2>주 평가의 반복별 결과</h2><table><tr><th>반복 / 시드</th><th>오탐 감소</th><th>추가 병적 누락</th><th>요구 조건</th></tr>{repeat_table}</table></section><section><h2>비교의 공정성과 저장</h2><p>기존 분할 시드 101·211·307·401·503을 그대로 사용했습니다. 기준36 예측은 해당 환자 분할과 모델 시드가 정확히 일치하는 저장 결과를 재사용했습니다. 새 보조 모델은 내부 225회, 최종 75회 모두 새로 학습했습니다. 각 모델의 결측 대체·스케일은 해당 훈련 기록으로만 계산했습니다. 테스트 기록과 전문가 투표 수·결과 정보는 특징으로 넣지 않았습니다.</p><p>25개 외부 분할의 기준값을 모두 확정한 뒤 새 외부 예측을 생성했습니다. 최종 75개 모델의 저장/재로드 예측 차이 최대 {audit['max_reload_delta']:.2g}. GPU {audit['gpu']}. 새로운 신호 특징 추가나 기록 삭제, 라벨 변경은 없습니다. 정상 판정과 이진 점수는 기존36을 유지하며 이번 실험의 개선 대상으로 세지 않습니다.</p><p class="note">468건을 5번 평가한 것이며 2340명의 독립 환자 자료가 아닙니다. 같은 CTU 데이터를 반복 탐색했으므로 독립 검증으로 해석할 수 없습니다. 병적 62건 전체를 놓치지 않는 조건이 아니라, 기준 모델이 잡던 병적을 추가로 놓치지 않는 조건을 평가했습니다. 외부 결과에서 좋아 보이는 설정으로 모델을 자동 교체하지 않았습니다.</p><p>{' · '.join('<a href="'+n+'">'+n+'</a>' for n in links)}</p></section></html>'''
    (OUT/'REPORT.html').write_text(html,encoding='utf-8')
    for link in re.findall(r'(?:href|src)="([^"]+)"',html):assert (OUT/link).is_file(),link
    shutil.copy2(__file__,OUT/'report_runner.py');write_json(OUT/'report_audit.json',dict(passed=True,all_25_fold_thresholds_recomputed=True,all_225_inner_training_id_sets_checked=True,all_outer_decisions_replayed=True,all_metrics_recomputed=True,links_verified=True,report_sha256=sha256(OUT/'REPORT.html')))
    print(json.dumps(dict(methods=summary,consistent_goal_methods=consistent,observed_zero_extra_miss_with_any_fp_gain=safe_observed),indent=2))
if __name__=='__main__':main()
