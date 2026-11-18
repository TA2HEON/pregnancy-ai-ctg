import json,re,shutil
import numpy as np
from scipy.stats import binomtest
from report_path33 import OUT,ROOT,read
from ctg.data import write_json,sha256

a=np.load(OUT/'features.npz');ids=a['record_ids'];y=a['y'];by=a['binary_y'];ok=by>=0
results=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
preds={n:read(OUT/f'{n}_predictions.csv') for n in results}
def bp(n):return np.array([float(preds[n][int(r)]['p_suspicious'])+float(preds[n][int(r)]['p_pathological']) for r in ids])>=.5
old=bp('base26');paired={}
for name in results:
    p=bp(name);better=int(sum(ok&(old!=by)&(p==by)));worse=int(sum(ok&(old==by)&(p!=by)))
    paired[name]=dict(new_correct=better,new_wrong=worse,exact_mcnemar_p=float(binomtest(better,better+worse,.5).pvalue) if better+worse else 1.)
ar=read(OUT/'all_record_audit.csv');ff=read(OUT/'engineered_features.csv')
examples=[]
for rid in [1027,1224]:
    examples.append(dict(record_id=rid,original_minute_range=float(ar[rid]['fhr_median_minute_p90_range']),residual_minute_range=float(ff[rid]['residual_minute_range_median']),residual_low_fraction=float(ff[rid]['residual_minute_low_fraction']),prediction_temporal36=int(preds['temporal36'][rid]['predicted_class'])))
protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
for p,h in protocol['source_hashes'].items():assert sha256(p)==h,p
snapshot=OUT/'code';snapshot.mkdir(exist_ok=True)
for p in [ROOT/'audit_path33.py',ROOT/'retest_path33_gpu.py',ROOT/'report_path33.py',ROOT/'finish_path33.py',ROOT/'ctg/audited_features.py']:
    shutil.copy2(p,snapshot/p.name)
conclusion=dict(recommendation='Temporal36 is a promising exploratory feature baseline; no production replacement. Independent inner-selected track also improves binary accuracy but not three-class accuracy.',binary_paired=paired,examples=examples,source_hashes_unchanged=True,limitations='Same previously inspected cohort. 33-case recovery is a selected subgroup result. No attribution to a specific feature or expert rationale. New proxies are not clinical STV or validated baseline/deceleration measurements.')
write_json(OUT/'conclusion.json',conclusion)
addition=f'''<section id="conclusion"><h2>검토 결론과 구체적 예</h2><p><strong>입력 구간이나 보간 버그보다, 시간 정보를 요약하는 방식의 한계가 더 유력합니다.</strong> 튐 제거만으로 33건의 예측은 바뀌지 않았습니다. 시간·변동성 특징은 9건을 되찾았고, 이진 정확도 83.69→86.05%(390→401/466), 주 평가 선택도 83.69→85.19%(397/466)였습니다. 그러나 3분류 정확도는 73.93→73.72%(시간 특징), 73.50%(주 평가)로 개선되지 않았습니다.</p><p>시간 특징 모델의 병적 재현율은 24→30/62지만 병적 오탐은 5→19건입니다. 기존 병적 정답 24건 중 3건을 의심으로 놓쳤고, 기존 병적→의심 33건 중 9건을 되찾아 순증 6건입니다. 병적→정상 5건은 모두 의심으로 옮겨갔습니다. 이진 오탐은 28→25건, 누락은 48→40건입니다. 이는 두 가지 분류 목적의 차이를 보여줍니다.</p><p>예: 1224는 전문가 9명 중 8명이 병적으로 판정했습니다. 기존 분 단위 변화 폭 중앙값은 26.01bpm인데, 느린 추세를 분리한 잔차 변화 폭은 4.36bpm이며 계산 가능한 분의 55.17%가 연구용 5bpm 기준 미만입니다. 파형의 큰 하강·회복과 그 사이의 작은 흔들림을 전체 변화 폭 하나로 함께 요약하면 구분이 흐려질 수 있습니다. 시간 특징을 추가한 모델은 이 기록을 의심→병적으로 바꿨습니다. 전문가의 실제 판독 근거나 이 한 특징의 인과적 기여가 입증된 것은 아닙니다.</p><p>1027은 유효 전문가 8명 전원이 병적으로 판정했고 시간 특징 모델에서 의심→병적으로 바뀌었습니다. UC는 수치상 유효율이 100%이지만 긴 평탄 구간이 보입니다. 따라서 현재의 ‘유효율’은 범위 내 값 비율이며 실제 수축 정보의 풍부함을 보장하지 않습니다. UC 품질을 별도로 측정하는 것은 후속 과제이며 이번에는 새 기준으로 기록을 제외하지 않았습니다.</p><p>시간 특징 모델의 이진 대응 비교: 새로 맞힌 {paired['temporal36']['new_correct']}건, 새로 틀린 {paired['temporal36']['new_wrong']}건, exact McNemar p={paired['temporal36']['exact_mcnemar_p']:.3f}. 이 수치는 반복 탐색을 보정하지 않은 기술적 확인이며 일반화 향상을 확정하지 않습니다.</p><p>다음 기준 후보는 temporal36으로 보존했습니다. 기존 모델 자동 교체는 하지 않았으며, 추가 변경은 별도 실험으로 평가해야 합니다. <a href="conclusion.json">최종 수치·제한사항</a></p></section>'''
report=OUT/'REPORT.html';html=report.read_text(encoding='utf-8').replace('</html>',addition+'</html>');report.write_text(html,encoding='utf-8')
for link in re.findall(r'(?:href|src)="([^"]+)"',html):
    if not link.startswith('http'):assert (OUT/link).is_file()
audit=json.loads((OUT/'report_audit.json').read_text(encoding='utf-8'));audit.update(report_sha256=sha256(report),final_source_hashes_unchanged=True,binary_paired_recounted=True);write_json(OUT/'report_audit.json',audit)
print(json.dumps(conclusion,indent=2))
