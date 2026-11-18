import csv,json,re
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from ctg.data import write_json,sha256

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/method_search_gpu_20261026'
FIX=ROOT/'runs/fixed_features_gpu_20261026'
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return {int(r['record_id']):r for r in csv.DictReader(f)}
def main():
    a=np.load(OUT/'inputs.npz');ids=a['record_ids'];y=a['y'];by=a['binary_y'];mask=by>=0
    old=rows(ROOT/'runs/tabiclv2_macro_f1_reselect_20261026/macro_f1_oof_predictions.csv')
    oldp=np.array([int(old[int(r)]['predicted_class']) for r in ids])
    result=json.loads((FIX/'results.json').read_text());paired={}
    for name,m in result.items():
        rr=rows(FIX/f'{name}_predictions.csv');assert set(rr)==set(map(int,ids))
        p=np.array([int(rr[int(r)]['predicted_class']) for r in ids]);b=np.array([float(rr[int(r)]['p_suspicious'])+float(rr[int(r)]['p_pathological']) for r in ids])>=.5
        assert int(sum(p==y))==m['three_class']['correct']
        assert abs(f1_score(y,p,average='macro')-m['three_class']['macro_f1'])<1e-12
        assert int(sum(b[mask]==by[mask]))==m['binary']['correct']
        better=int(sum((oldp!=y)&(p==y)));worse=int(sum((oldp==y)&(p!=y)))
        paired[name]=dict(new_correct=better,new_wrong=worse,exact_mcnemar_p=float(binomtest(better,better+worse,.5).pvalue) if better+worse else 1.)
    table=''.join(f'<tr><td>{n}</td><td>{m["three_class"]["accuracy"]:.2%} ({m["three_class"]["correct"]}/468)</td><td>{m["three_class"]["macro_f1"]:.3f}</td><td>{m["three_class"]["recall"][2]:.2%}</td><td>{m["binary"]["accuracy"]:.2%}</td></tr>' for n,m in result.items())
    addition=f'''<section id="final-recommendation"><h2>最終 결과: 특징 수만 바꾼 통제 실험</h2><p>주 탐색의 외부 평가 결과를 확인하기 전에 추가 실험을 선언했습니다. 같은 분할·학습 기록·시드·확정 라벨을 사용하고, 고정된 사전학습 TabICL의 입력 특징만 바꿨습니다. 3개 구성 × 5개 분할을 모두 보고합니다.</p><table><tr><th>특징</th><th>3분류 정확도</th><th>Macro-F1</th><th>병적 재현율</th><th>이진 정확도</th></tr>{table}</table><p>관찰상 가장 좋은 구성은 base26입니다. 기존 GPU 미세조정 모델 대비 3분류 정답은 345→346건, Macro-F1은 0.677→0.685, 이진 정답은 390/466으로 같습니다. 기존 대비 새로 맞힌 건수 {paired['base26']['new_correct']}, 새로 틀린 건수 {paired['base26']['new_wrong']}, 정확도 차이의 대응 exact McNemar p={paired['base26']['exact_mcnemar_p']:.3f}입니다. 한 건 차이이며 여러 방법을 같은 데이터로 비교했으므로 확정적인 개선으로 해석하지 않습니다.</p><h3>추천 방법론</h3><p>다음 검증의 기준 모델은 기본 26개 특징 + 고정 사전학습 TabICL로 두는 것이 합리적입니다. 이번 데이터에서는 추가 미세조정 없이 기존 성능과 비슷했고, 특징 추가·앙상블의 이득은 입증되지 않았습니다. 기존 모델을 자동 교체하지 않았습니다.</p><ol><li>새로운 병원 기록에서 전문가가 판독한 정확한 시간 구간과 정상/의심/병적 라벨을 확보하고, 현재 모델 선택에 쓰지 않은 별도 평가 세트를 구성합니다. 현재 병원 파일에는 정답이 없어 임상 정확도는 알 수 없습니다.</li><li>신호 단절·보간 여부를 명시하고, 감속 지속시간·회복·자궁수축과의 관계를 실제 파형에서 검증한 뒤 특징을 개선합니다. 이번에 추가한 사건 특징은 연구용 근사치로, 추가만으로 성능이 좋아지지 않았습니다.</li><li>병적 누락을 줄이는 목적이라면 정확도와 별도로 병적 재현율·정밀도를 목표로 정합니다. 병적 가중 앙상블은 62건 중 30건을 찾았지만, 기존은 23건을 찾았고 병적 오탐은 7→18건으로 늘었습니다.</li><li>모델/임계값은 내부 검증에서 고정하고, 새 환자·장비·병원의 잠긴 평가 데이터에서 한 번 검증합니다. 동일 CTG의 여러 구간은 같은 분할에 두어야 합니다.</li></ol><p>3분류 평가는 원래 3분류 다수결 라벨 468건, 이진 평가는 전문가의 정상 vs 의심+병적 직접 다수결을 사용하고 동률 2건을 제외한 466건입니다. 두 정확도는 서로 다른 정답 체계이므로 직접적인 난이도 비교에는 주의가 필요합니다. 이진 확률은 의심+병적의 합이며 기본 임계값은 0.5입니다.</p><p><a href="../fixed_features_gpu_20261026/results.json">특징 통제 실험 수치</a> · <a href="../fixed_features_gpu_20261026/protocol.json">사전 선언</a> · <a href="final_recommendation.json">최종 검증 기록</a></p></section>'''
    addition=addition.replace('最終','최종')
    report=OUT/'REPORT.html';doc=report.read_text(encoding='utf-8');doc=doc.replace('</html>',addition+'</html>');report.write_text(doc,encoding='utf-8')
    write_json(OUT/'final_recommendation.json',dict(recommended_reference='Frozen TabICLv2 with base26',status='Exploratory; no established accuracy improvement; existing model unchanged',fixed_features=result,paired_accuracy_comparison=paired,all_fixed_metrics_independently_recounted=True,report_sha256=sha256(report)))
    for p in re.findall(r'(?:href|src)=[\"\']([^\"\']+)',doc):
        if not p.startswith(('http','#')):assert (OUT/p).is_file(),p
    print(json.dumps(paired,indent=2));print('Final report and local links verified.')
if __name__=='__main__':main()
