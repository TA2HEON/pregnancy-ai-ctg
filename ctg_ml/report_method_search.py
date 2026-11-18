"""Independent metric recount and readable comparisons for completed GPU search."""
import csv,json,os,re
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from ctg.data import write_csv,write_json,sha256
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/method_search_gpu_20261026'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    results=json.loads((OUT/'results.json').read_text());audit=json.loads((OUT/'audit.json').read_text());assert audit['passed']
    inputs=np.load(OUT/'inputs.npz');ids=inputs['record_ids'];y=inputs['y'];by=inputs['binary_y'];eligible=by>=0
    oldroot=ROOT/'runs/tabiclv2_macro_f1_reselect_20261026'
    old={int(r['record_id']):r for r in read(oldroot/'macro_f1_oof_predictions.csv')}
    old3=np.array([int(old[int(r)]['predicted_class']) for r in ids]);oldb=np.array([float(old[int(r)]['p_suspicious'])+float(old[int(r)]['p_pathological']) for r in ids])>=.5
    paired=[];foldrows=[]
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    for name,result in results.items():
        rr={int(r['record_id']):r for r in read(OUT/f'{name}_predictions.csv')};assert set(rr)==set(map(int,ids))
        yp=np.array([int(rr[int(r)]['predicted_class']) for r in ids]);bp=np.array([float(rr[int(r)]['binary_score'])>=float(rr[int(r)]['binary_threshold']) for r in ids])
        assert sum(yp==y)==result['three_class']['correct'] and abs(f1_score(y,yp,average='macro')-result['three_class']['macro_f1'])<1e-12
        assert sum(bp[eligible]==by[eligible])==result['binary']['correct']
        assert confusion_matrix(y,yp,labels=[0,1,2]).tolist()==result['three_class']['confusion_matrix']
        paired.append(dict(track=name,three_new_correct=int(sum((old3!=y)&(yp==y))),three_new_wrong=int(sum((old3==y)&(yp!=y))),binary_new_correct=int(sum(eligible&(oldb!=by)&(bp==by))),binary_new_wrong=int(sum(eligible&(oldb==by)&(bp!=by)))))
        for k,plan in enumerate(protocol['outer_ids'],1):
            m=np.isin(ids,plan['test']);foldrows.append(dict(track=name,fold=k,n=int(m.sum()),accuracy=float(np.mean(yp[m]==y[m])),macro_f1=float(f1_score(y[m],yp[m],labels=[0,1,2],average='macro')),path_recall=float(np.mean(yp[m&(y==2)]==2))))
    write_csv(OUT/'paired_vs_previous.csv',paired);write_csv(OUT/'fold_metrics.csv',foldrows)
    baseline=json.loads((oldroot/'comparison.json').read_text())
    primary=results['ensemble'];binary=results['binary_selected'];oldr=baseline['three_class']['macro_f1'];oldbinary=baseline['binary']['macro_f1']
    best3=max((n for n in results if n!='binary_selected'),key=lambda n:results[n]['three_class']['macro_f1'])
    bestbin=max(results,key=lambda n:results[n]['binary']['accuracy'])
    conclusion=dict(primary=primary,previous_three_class=oldr,previous_binary=oldbinary,binary_predeclared=binary,best_observed_3class_track=best3,best_observed_binary_track=bestbin,warning='Observed track ranking is exploratory, not independent confirmation of a best method',paired=paired)
    write_json(OUT/'conclusion.json',conclusion)
    os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    names=['기존 3분류','XGB 가중치','XGB 투표','CatBoost','TabICL 문맥','선택 단일','주 앙상블','병적 가중','이진 목표']
    rr=[dict(three_class=oldr,binary=oldbinary)]+list(results.values())
    fig,axs=plt.subplots(2,1,figsize=(14,9),layout='constrained');xx=np.arange(len(rr))
    axs[0].bar(xx-.18,[r['three_class']['macro_f1'] for r in rr],.36,label='Macro-F1');axs[0].bar(xx+.18,[r['three_class']['recall'][2] for r in rr],.36,label='병적 재현율');axs[0].set(ylim=(0,1),xticks=xx,xticklabels=names);axs[0].legend()
    axs[1].bar(xx,[100*r['binary']['accuracy'] for r in rr],color='#398c88');axs[1].set(ylim=(0,100),xticks=xx,xticklabels=names,ylabel='이진 정확도 (%)');axs[1].bar_label(axs[1].containers[0],fmt='%.1f',padding=3)
    fig.suptitle('CTG 방법론 비교 · 반복 내부 평가 · 외부 검증 아님');fig.savefig(OUT/'comparison.png',dpi=130);plt.close(fig)
    table=''.join(f"<tr><td>{name}</td><td>{r['three_class']['correct']}/468 ({r['three_class']['accuracy']:.2%})</td><td>{r['three_class']['macro_f1']:.3f}</td><td>{r['three_class']['recall'][2]:.2%}</td><td>{r['binary']['correct']}/466 ({r['binary']['accuracy']:.2%})</td></tr>" for name,r in [('기존 Macro-F1 재선택',rr[0]),('이번 주 평가 앙상블',primary),('이번 이진 목표 선택',binary)])
    choices=read(OUT/'selected_methods.csv')
    selection_table=''.join(f"<tr><td>{r['fold']}</td><td>{r['family']}</td><td>{r['feature']}</td><td>{r['mode']}</td><td>{float(r['weight']):.2f}</td></tr>" for r in choices if r['track']=='ensemble')
    # Univariate family comparisons are not treated as causal proof of training method effects.
    addition=f'''<section id="interpretation"><h2>이전 결과 대비와 해석</h2><table><tr><th>방법</th><th>3분류 정답</th><th>Macro-F1</th><th>병적 재현율</th><th>이진 정답</th></tr>{table}</table><img src="comparison.png" style="width:100%"><p>미리 정한 주 평가 앙상블은 이전 대비 Macro-F1 {primary['three_class']['macro_f1']-oldr['macro_f1']:+.3f}, 3분류 정답 {primary['three_class']['correct']-oldr['correct']:+d}건, 이진 정답 {primary['binary']['correct']-oldbinary['correct']:+d}건입니다. 이진 목표로 별도 선택한 방식은 정상 오탐 {binary['binary']['confusion_matrix'][0][1]}건, 확인 필요 누락 {binary['binary']['confusion_matrix'][1][0]}건입니다.</p><p>관찰한 Macro-F1 최고 트랙은 {best3}, 이진 정확도 최고 트랙은 {bestbin}입니다. 여러 외부 결과를 본 뒤의 순위이므로 독립적으로 검증된 최적 방법을 뜻하지 않습니다. 기존 모델은 GPU 미세조정+체크포인트 선택을 포함하며 이번 TabICL 후보는 가중치가 고정되어 조건이 다릅니다.</p><h3>주 평가에서 내부 검증으로 실제 선택한 구성</h3><table><tr><th>외부 분할</th><th>모델</th><th>특징</th><th>학습 방식</th><th>혼합 비율</th></tr>{selection_table}</table><p>soft=전문가 투표 비율, mixed=확정 라벨과 투표 비율 절반씩, path2/4=병적 가중치, balanced=클래스 균형, agreement=완만한 합의도 가중치, hard=원래 확정 라벨입니다. 특징/가중치/모델이 함께 선택되므로 한 요소만의 효과라고 단정하지 않습니다.</p><p>현재 데이터에서는 ‘최대 정확도’와 ‘병적을 놓치지 않는 것’이 같은 목표가 아닙니다. 실제 적용 기준은 누락과 오탐의 허용 수준을 먼저 정한 뒤 내부 검증에서 선택해야 합니다. 병원 파일은 판독 정답이 없어 이번 비교의 정확도 평가에 사용하지 않았습니다.</p><p><a href="paired_vs_previous.csv">이전 모델 대비 바뀐 정오 수</a> · <a href="fold_metrics.csv">분할별 지표</a> · <a href="conclusion.json">핵심 비교 수치</a></p></section>'''
    report=OUT/'REPORT.html';doc=report.read_text(encoding='utf-8');doc=doc.replace('</html>',addition+'</html>');report.write_text(doc,encoding='utf-8')
    for p in re.findall(r'(?:href|src)=[\"\']([^\"\']+)',doc):
        if not p.startswith('http'):assert (OUT/p).is_file(),p
    write_json(OUT/'independent_recount.json',dict(passed=True,records468_unique=True,all_track_metrics_recounted=True,all_report_links_exist=True,report_sha256=sha256(report)))
    print(json.dumps(conclusion,indent=2))
if __name__=='__main__':main()
