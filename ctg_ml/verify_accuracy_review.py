"""Verify the frozen packet and add a concrete technical review agenda."""
import csv
import json
import re
from pathlib import Path
from ctg.data import sha256, write_json

ROOT=Path(__file__).resolve().parent/'reports/accuracy_review_steps123_20261019'
lock=json.loads((ROOT/'baseline_lock.json').read_text(encoding='utf-8'))
for entry in lock['source_manifest']:
    assert sha256(entry['source'])==entry['sha256']
    if entry['snapshot']:
        assert sha256(ROOT/entry['snapshot'])==entry['sha256']
with (ROOT/'all_468_checks.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==468
assert sum(r['true_class']==r['predicted_class'] for r in rows)==378
assert all(r['waveform_exact_match']=='True' and r['feature_match']=='True' for r in rows)
path=ROOT/'REPORT.html'
doc=path.read_text(encoding='utf-8')
marker='<section id="concrete-findings">'
if marker not in doc:
    agenda='''<section id="concrete-findings"><h2>이번 점검에서 좁혀진 확인 대상</h2>
    <ul><li><b>2014·2015:</b> 오답 14건 중 2건은 분만 2기 경계가 없어 기록 종료점을 사용했습니다. 같은 규칙은 전체 468건 중 12건에 적용됩니다. 실제 판독 창과 일치하는지 우선 확인합니다.</li>
    <li><b>1155:</b> 현재 입력 특징 26개 중 3개가 NaN입니다. 캐시 손상이 아니라 같은 입력에서 재현되는 결측 특징이며, 해당 신호와 모델의 특징 결측 처리 영향을 검토합니다.</li>
    <li><b>1032:</b> 0 초과 50 미만 FHR 표본 18개가 현재 필터를 통과합니다. 자동 제거하지 않았으며 원 신호와 함께 확인할 대상입니다.</li>
    <li><b>1032·1044·1426:</b> 같은 전문가의 반복 판독 사이에 step 2 값이 달라지는 경우가 있습니다. 기존 첫 CSV 행 정책을 유지했으며, 시간상 최초 판독이라고 해석하지 않습니다.</li>
    <li><b>오답 14건 중 13건:</b> 1초 집계 때 일부 유효 FHR 표본도 제외됩니다. 이는 UC와의 상관 등 초 단위 계산에 해당하며, 모델 입력 전체에서 해당 표본이 사라진다는 뜻은 아닙니다.</li></ul>
    <p>위 항목은 점검 우선순위이며 오류의 원인이라는 결론은 아닙니다. 14건 밖의 정답 비교군에서도 동일 현상이 있는지 CSV와 파형을 함께 확인합니다.</p></section>'''
    doc=doc.replace('<section><h2>다음 단계로 넘길 조건</h2>',agenda+'<section><h2>다음 단계로 넘길 조건</h2>')
    path.write_text(doc,encoding='utf-8')
links=re.findall(r'(?:src|href)=[\"\']([^\"\']+)',doc)
local=[p for p in links if not p.startswith(('https:','http:','#'))]
assert all((ROOT/p).is_file() for p in local)
assert len(list((ROOT/'plots').glob('*.png')))==41
write_json(ROOT/'packet_verification.json',dict(all_original_hashes_match=True,all_snapshot_hashes_match=True,metrics_independently_recounted=True,local_links_checked=len(local),all_local_links_exist=True,plot_count=41,report_sha256=sha256(path)))
print('PASS: frozen sources, copies, 378/468 predictions, 41 plots, and all report links.')
