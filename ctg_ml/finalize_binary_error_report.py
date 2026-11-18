import csv,json,re
from pathlib import Path
from ctg.data import sha256,write_json
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports/binary_majority_errors_20261026'
report=OUT/'REPORT.html'
doc=report.read_text(encoding='utf-8')
titles={'class':'정답별 오탐과 누락','original_class':'기존 3분류별 분포','support':'전문가 지지율','quality':'FHR 신호 유효 비율','class_support':'같은 클래스 안에서 본 전문가 지지율','class_quality':'같은 클래스 안에서 본 신호 품질','support_quality':'전문가 지지율과 신호 품질을 함께 비교','gap':'가장 긴 연속 결측','threshold':'판정 경계와의 거리','fold':'분할별 변동','label_change':'정답 변경 기록의 결과'}
for key,name in titles.items():doc=doc.replace(f'<h2>{key}</h2>',f'<h2>{name}</h2>')
addition='''<section id="recommendations"><h2>분석 결론과 개선 우선순위</h2>
<p><b>1. 이진 집계 충돌 11건은 이번에 모두 맞혔습니다.</b> 남은 오답 83건은 다른 기록들입니다. 기존 모델과 공통 오답이 71건이고, 새 라벨에서 미세조정 전후에는 2건 개선·2건 악화만 발생했습니다. 현재 설정의 학습 반복만으로 큰 개선을 기대할 근거는 약합니다.</p>
<p><b>2. 전문가 의견의 차이를 학습에 반영할 후보를 시험합니다.</b> 지지율 80% 미만은 251건 중 66건 오답(26.3%), 80% 이상은 215건 중 17건 오답(7.9%)입니다. 같은 정상 클래스에서도 33.3% 대 6.7%로 차이가 남습니다. 5대 4와 9대 0을 같은 확정 라벨로 처리하는 대신 투표 비율 목표 또는 완만한 합의도 가중치를 별도 실험할 근거입니다. 투표는 학습 목표·가중치로만 사용하고 추론 입력에는 넣지 않습니다. 어려운 기록을 평가에서 제외하지 않습니다. 표준 TabICL 분류기에 연속 라벨을 그대로 넣는 방식은 사용하지 않으며, 지원되는 손실 또는 별도 비교 모델로 구현 적합성을 검토해야 합니다. <a href="https://proceedings.mlr.press/v216/sucholutsky23a.html">소프트 라벨 감독 정보에 관한 연구</a>는 일반적 근거이며 CTG 개선을 보장하지 않습니다.</p>
<p><b>3. 심박수 요약 통계를 넘어 시간적 형태를 표현하는 것이 핵심 후보입니다.</b> 정상 오탐군의 전체 FHR 표준편차 중앙값은 15.90, 정상 정답군은 10.79 bpm입니다. 의심·병적 누락군은 12.71, 검출군은 17.88 bpm입니다. 110 미만 비율도 정상 오탐 7.66% 대 정상 정답 2.84%, 의심·병적 누락 3.70% 대 검출 12.29%입니다. 단순 수치상 비슷해 보이는 서로 다른 판독을 분리할 정보가 부족할 가능성이 있습니다. 이는 연관성으로 확인한 가설이며 모델의 인과적 중요도는 아닙니다. 기준선 변화, 하강의 깊이·지속·회복, 수축과의 시간 관계를 소수씩 추가하고 파형 위에서 추출 정확성을 먼저 확인합니다. 이미 175개 단순 확장 특징 실험은 개선되지 않았으므로 개수 늘리기를 반복하지 않습니다.</p>
<p><b>4. 구간·파형 검토는 고합의·고유효 오답 6건부터 시작합니다.</b> 1032, 1088, 1143, 1155, 1426, 1446입니다. 1143은 정상 9표인데 점수 0.660, 1155는 병적 9표인데 0.327, 1446은 정상/의심/병적 1/1/7인데 0.052입니다. 모델의 특징·구간 정렬과 전문가의 실제 판단 근거를 함께 검토할 대상이며 임의로 라벨을 수정하지 않습니다. 전문가가 본 임상정보와 파형만 사용하는 모델의 입력 차이도 확인해야 합니다.</p>
<p><b>5. 결측 처리는 보조 개선으로 검토합니다.</b> 가장 긴 결측 180초 이상은 110건 중 28건 오류(25.5%), 60초 미만은 318건 중 47건 오류(14.8%)입니다. 하지만 FHR 유효 90% 이상에서도 29건을 틀리고, 정상 클래스에서 유효 80% 기준 오류율은 거의 차이가 없습니다. 결측만 해결하면 된다고 볼 수 없습니다. 이벤트 계산의 관찰 가능 시간·경계 절단·품질 표시를 개선 후보로 삼고, 긴 결측을 실제 관측처럼 보간하지 않습니다.</p>
<p><b>임계값 조정만으로 해결되지는 않습니다.</b> 경계 점수 0.4~0.6의 오답은 25건이고 나머지 58건은 그 밖입니다. 잘못된 쪽으로 0.8 이상 점수를 준 오답도 16건입니다. 임계값 후보는 내부 검증에서만 선택하며, 83건을 보고 정답이 가장 많아지는 값을 선택하지 않습니다.</p>
<p>실행 순서는 고합의 6건의 원인 검토 → 기존 특징을 고정한 투표 정보 학습 실험 → 검증된 시간 특징 추가 실험 → 효과가 있는 방법만 결합입니다. 정확도와 함께 정상 오탐·확인 필요 누락·기록별 순증 개선을 비교합니다. 이 사후 분석으로 이미 관찰한 5분할은 개발 비교용이며 최종 일반화 평가는 별도 환자 자료가 필요합니다.</p></section>'''
if 'id="recommendations"' not in doc:doc=doc.replace('<section><h2>해석 한계</h2>',addition+'<section><h2>해석 한계</h2>')
report.write_text(doc,encoding='utf-8')
with (OUT/'all466.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
assert len(rows)==466 and len({r['record_id'] for r in rows})==466
assert sum((float(r['score'])>=.5)!=bool(int(r['true_class'])) for r in rows)==83
assert sum(r['wrong']=='True' and float(r['support'])<.8 for r in rows)==66
assert sum(r['wrong']=='True' and r['changed_label']=='True' for r in rows)==0
analysis=json.loads((OUT/'analysis.json').read_text(encoding='utf-8'))
assert all(sha256(p)==h for p,h in analysis['source_hashes'].items())
links=re.findall(r'(?:src|href)=[\"\']([^\"\']+)',doc)
assert all((OUT/p).is_file() for p in links if not p.startswith('http'))
write_json(OUT/'verification.json',dict(all466_unique=True,errors83_recounted=True,low_support66_recounted=True,changed_label_errors_zero=True,sources_unchanged=True,all_local_report_links_exist=True,report_sha256=sha256(report)))
print('PASS: 466 unique records, 83 errors, 66 lower-support errors; sources unchanged; all report links valid.')
