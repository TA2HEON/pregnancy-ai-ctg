import json,re,shutil
import numpy as np
from retest_falsepath19 import ROOT,OUT,read,scores
from ctg.data import write_json,write_csv,sha256

folder=OUT/'consensus';a=np.load(OUT/'features.npz');ids=a['record_ids'];y=a['y'];rr=json.loads((folder/'results.json').read_text(encoding='utf-8'));ss=np.load(OUT/'outer_scores.npz');old=ss['baseline'].argmax(1)
for name,z in rr.items():
    rows=read(folder/f'{name}_predictions.csv');p=np.array([int(rows[int(r)]['predicted_class']) for r in ids]);assert scores(y,p)=={k:z[k] for k in scores(y,p)}
    if name=='fixed_unanimous':
        expected=old.copy();veto=(old==2)&np.all(np.column_stack([ss[n] for n in ['context46','specialist36','specialist46']])<.5,axis=1);expected[veto]=1;np.testing.assert_array_equal(p,expected)
        assert sum((y==2)&(old==2)&(p!=2))==0
allrows=read(OUT/'target19_before_after.csv');guard=read(folder/'guarded_unanimous_predictions.csv');fixed=read(folder/'fixed_unanimous_predictions.csv');beforeafter=[]
for rid,row in allrows.items():beforeafter.append(row|dict(guarded_unanimous=int(guard[rid]['predicted_class']),fixed_unanimous=int(fixed[rid]['predicted_class'])))
write_csv(OUT/'target19_before_after.csv',beforeafter)
flags=json.loads((folder/'selection_lock.json').read_text(encoding='utf-8'))['flags'];fixedr=rr['fixed_unanimous']
section=f'''<section id="conservative-followup"><h2>추가 실험: 세 보조 모델이 모두 동의할 때만 낮추기</h2><p>첫 실험이 병적 2건을 새로 놓친 뒤, 세 보조 구성(context46·전담36·전담46)이 모두 의심 확률 우세일 때만 병적→의심으로 낮추는 고정 규칙을 추가했습니다. 임계값은 모두 0.5이며 튜닝하지 않았고, 정상 판정과 의심→병적 승격은 건드리지 않았습니다. 첫 실험의 외부 결과를 본 뒤 만든 추가 분석이므로 독립 검증으로 해석할 수 없습니다.</p><table><tr><th>방식</th><th>3분류 정확도</th><th>병적 검출</th><th>병적 오탐</th><th>기존 병적 새 누락</th></tr><tr><td>기존36</td><td>73.72%</td><td>30/62</td><td>19</td><td>0</td></tr><tr><td>고정 3모델 만장일치 · 탐색적</td><td>{fixedr['accuracy']:.2%}</td><td>{fixedr['path_tp']}/62</td><td>{fixedr['path_fp']}</td><td>{fixedr['original30_path_lost']}</td></tr><tr><td>내부 보존 검증 통과 시에만 적용</td><td>73.72%</td><td>30/62</td><td>19</td><td>0</td></tr></table><p>고정 규칙은 1127·1423을 병적→의심으로 바꿨고 기존 병적 30건은 모두 유지했습니다. 병적 정밀도 61.22→63.83%, Macro-F1 0.691→0.697입니다. 두 기록은 모두 전문가 의심 6표/병적 3표였습니다.</p><p class="note"><strong>하지만 안정적인 개선으로 채택할 단계는 아닙니다.</strong> 같은 규칙은 내부 검증 1·2·4번 분할에서 기존 병적을 각각 3·1·2건 놓쳤고, 3·5번에서는 오탐 감소가 없었습니다. 내부 검증에서 병적을 보존하고 오탐을 줄일 때만 허용하는 방식은 모든 분할에서 기존 모델로 되돌아갔습니다. 따라서 최종 평가에서 두 건이 좋아졌다는 이유로 자동 교체하지 않았습니다.</p><p>보수적 재검토 방식은 후보로 저장하되, 현재 권장 모델은 기존36을 유지합니다. 오탐 감소만 보면 전담 모델이 유리한 경우가 있지만 기존 병적을 놓치는 대가가 있었습니다. 다음 개발에서 분리해야 할 핵심은 ‘변동성 저하 자체’와 ‘지속되는 저하·회복 양상을 포함한 병적 패턴’이며, 단순한 임계값 상향은 이번 요구를 충족하지 못했습니다.</p><p><a href="consensus/protocol.json">추가 실험 선언</a> · <a href="consensus/results.json">추가 실험 전체 지표</a> · <a href="consensus/selection_lock.json">내부 보존 검증 결과</a> · <a href="target19_before_after.csv">모든 방법의 19건 전후 비교</a></p></section>'''
report=OUT/'REPORT.html';html=report.read_text(encoding='utf-8');html=html.replace('<section><h2>19건의 특징</h2>',section+'<section><h2>19건의 특징</h2>');report.write_text(html,encoding='utf-8')
for link in re.findall(r'(?:href|src)="([^"]+)"',html):assert (OUT/link).is_file(),link
for p in [ROOT/'check_falsepath19_consensus.py',ROOT/'finish_falsepath19.py']:shutil.copy2(p,OUT/'code'/p.name)
audit=json.loads((OUT/'report_audit.json').read_text(encoding='utf-8'));audit.update(report_sha256=sha256(report),consensus_results_recounted=True,unanimous_veto_replayed=True,unchanged_original_model=True);write_json(OUT/'report_audit.json',audit)
write_json(OUT/'conclusion.json',dict(primary_met_target=False,fixed_unanimous_observed_met_target=True,fixed_unanimous_corrected_ids=[1127,1423],guarded_unanimous_enabled_folds=0,recommendation='Keep temporal36. Unanimous veto is exploratory candidate only; inner sensitivity preservation failed or no specificity gain in all folds. No production replacement.',all_models_predictions_and_config_saved=True))
print('Final report, original-vs-new predictions, source snapshots and consensus audit saved.')
