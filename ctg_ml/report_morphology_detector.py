import json,csv
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/detector_morphology_20261027/final_nonoverlap'
def main():
    rr=json.loads((OUT/'results.json').read_text(encoding='utf-8'));assert len(rr)==10
    audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));assert audit['passed']
    selection=json.loads((OUT/'audit_selection.json').read_text(encoding='utf-8'));selected=selection['selected_ids']
    labels=dict(baseline36='기존36',old_detector48='36 + 기존 검출12',revised_detector48='36 + 수정 검출12')
    summary={};rows=[]
    for subset,count in [('methods',62),('not_visually_audited_460',58)]:
        summary[subset]={}
        for n in labels:
            mm=[r[subset][n] for r in rr];mean={k:float(np.mean([m[k] for m in mm])) for k in ['accuracy','macro_f1','path_tp','path_fp','additional_misses','new_path_detected','path_to_normal']};mean['path_fn']=count-mean['path_tp']
            summary[subset][n]=dict(mean=mean,strict_goal_repeats=sum(m['strict_goal_met'] for m in mm),count_goal_repeats=sum(m['count_goal_met'] for m in mm),both_fn_fp_lower=sum(m['path_tp']>r[subset]['baseline36']['path_tp'] and m['path_fp']<r[subset]['baseline36']['path_fp'] for m,r in zip(mm,rr)),additional_miss_range=[min(m['additional_misses'] for m in mm),max(m['additional_misses'] for m in mm)])
            for r,m in zip(rr,mm):rows.append(dict(subset=subset,seed=r['seed'],method=n,path_fn=count-m['path_tp'],**{k:m[k] for k in ['accuracy','macro_f1','path_fp','additional_misses','new_path_detected','strict_goal_met']}))
    write_json(OUT/'summary.json',summary);write_csv(OUT/'comparison.csv',rows)
    z=np.load(OUT/'features.npz');ids=z['record_ids'];y=z['y'];changes=[]
    assert sum((y==2)&~np.isin(ids,selected))==58
    for n in list(labels)[1:]:
        lost=np.zeros(len(y),int);gain=lost.copy();fix=lost.copy();add=lost.copy();calls=lost.copy()
        for rep in range(1,11):
            o=np.load(OUT/f'repeat_{rep:02d}/oof.npz');b=o['baseline36'].argmax(1);p=o[n].argmax(1);lost+=(y==2)&(b==2)&(p!=2);gain+=(y==2)&(b!=2)&(p==2);fix+=(y!=2)&(b==2)&(p!=2);add+=(y!=2)&(b!=2)&(p==2);calls+=p==2
        for i,r in enumerate(ids):changes.append(dict(method=n,record_id=int(r),true_class=int(y[i]),visually_audited=int(r) in selected,path_calls=int(calls[i]),additional_miss_repeats=int(lost[i]),new_path_repeats=int(gain[i]),fp_corrected_repeats=int(fix[i]),fp_added_repeats=int(add[i])))
    write_csv(OUT/'record_changes.csv',changes)
    da=list(csv.DictReader((OUT/'all_record_detector_audit.csv').open(encoding='utf-8-sig')));selected_da=[r for r in da if int(r['record_id']) in selected];alltrans=sum(int(r['old_recovery_not_sustained10s']) for r in da);trans=sum(int(r['old_recovery_not_sustained10s']) for r in selected_da);events=sum(int(r['old_events']) for r in selected_da)
    body=['<h1>CTU 기저선·감속·회복 검출 점검과 수정 실험</h1><p>기존36개 모델의 반복 오답 중 병적 누락4건과 병적 오탐4건을 먼저 선정하여 파형을 직접 점검했습니다. 모두 기존10회 반복에서 같은 유형의 오답이었던 기록입니다. 이후 검출 규칙을 고정하고 기존 검출12개 및 수정 검출12개를 각각36개 특징에 추가해 GPU에서10개 시드×5분할 비교했습니다.</p><h2>확인한 문제</h2><ol><li><strong>긴 하강을 기준선 추정이 따라갑니다.</strong> 1156의 약21~24분,1169의 약18~22분에서 기존75백분위 기준선이 내려가며 사건의 깊이·길이를 축소하거나 나눕니다. 수정은10분 주변의 안정 수준을 추정하고 개별 사건 중에는 시작 기준을 고정합니다. 이것이 모든 실제 기저선 변화와 감속을 정확히 구분한다는 의미는 아닙니다.</li>',
    f'<li><strong>한 점의 반등을 회복으로 처리합니다.</strong> 점검8건의 기존 사건{events}개 중{trans}개는 최초 회복 지점 이후10초 안에 다시 기준 아래로 내려갔습니다. 전체468건에서는{alltrans}개입니다. 이는 기존 코드의 즉시 회복 기준과 지속 회복 기준이 불일치한다는 수치이며 전문가가 판정한 오검출 수가 아닙니다. 수정은10초 연속 회복을 요구합니다.</li>',
    '<li><strong>결측 때문에 시작·종료를 확인할 수 없는 사건이 있습니다.</strong> 1044·1093 등에서는 파형 공백이 길며,1169에서도 하강 중 공백이 있습니다. 수정 검출은 결측을 넘어 사건을 이어붙이지 않고 왼쪽/오른쪽 관측 제한을 따로 저장합니다. 결측으로 종료된 사건을 실제 회복으로 해석하지 않습니다.</li><li><strong>값이 유효해도 수축 정보가 없을 수 있습니다.</strong> 1188의 UC는30분 내내 평평합니다. 이는 수축이 없다는 확증이 아니라 수축과 감속의 시간 관계를 추정할 정보가 없다는 뜻입니다. 수정은 평평한 UC에서 수축 시점을 추정하지 않습니다. 기존 코드도 이 평평한 신호에서는 피크가 없었으므로, 이 사례에서 잘못된 수축을 제거했다고 주장하지 않습니다.</li></ol>',
    '<h2>합성 파형으로 확인한 수정</h2><p>140bpm에서100bpm으로240초 하강한 뒤 완전히 돌아오는 정답이 알려진 합성 신호에서 기존 검출은75초짜리2개 사건(총150초)으로 나눴습니다. 수정은240초짜리1개 사건으로 검출했습니다. 일시적 한 점 반등, 신호 공백, 기록 끝, 상승만 있는 경우 등의 테스트도 통과했습니다. 합성 테스트 통과는 실제 CTU 사건의 임상 정확도를 증명하지 않습니다.</p><h2>모델 비교: 반복 평균</h2><p>누락은 병적→정상/의심, 오탐은 정상/의심→병적입니다. 추가 누락은 기존에 맞혔던 병적 기록을 새로 놓치는 경우입니다. 다른 기록을 새로 맞혀도 추가 누락을 상쇄하지 않습니다.</p>']
    for subset,title in [('methods','전체468건: 병적62건'),('not_visually_audited_460','이번에 직접 파형을 점검한8건을 뺀460건: 병적58건')]:
        body.append(f'<h3>{title}</h3><table><tr><th>방법</th><th>정확도</th><th>Macro-F1</th><th>병적 누락</th><th>오탐</th><th>추가 누락</th><th>새로 발견</th><th>추가 누락0+오탐감소</th></tr>')
        for n,s in summary[subset].items():
            m=s['mean'];body.append(f'<tr><td>{labels[n]}</td><td>{m["accuracy"]:.2%}</td><td>{m["macro_f1"]:.3f}</td><td>{m["path_fn"]:.1f}</td><td>{m["path_fp"]:.1f}</td><td>{m["additional_misses"]:.1f}</td><td>{m["new_path_detected"]:.1f}</td><td>{s["strict_goal_repeats"]}/10</td></tr>')
        body.append('</table>')
    body.append('<p>460건 분석도 독립 검증이 아닙니다. 전체 CTU는 앞선 실험에서 반복 사용했고, 이번8건의 선정도 기존 모델 오답 정보를 이용했습니다. 학습·평가 기록 분리는 지켰지만 방법 설계 단계의 탐색 편향은 남습니다.</p><h2>수정 모델의 판단</h2>')
    s=summary['methods']['revised_detector48'];m=s['mean'];b=summary['methods']['baseline36']['mean'];old=summary['methods']['old_detector48']['mean']
    body.append(f'<p>기존36 대비 평균 병적 누락 변화 {m["path_fn"]-b["path_fn"]:+.1f}건, 오탐 변화 {m["path_fp"]-b["path_fp"]:+.1f}건입니다. 기존 검출12개를 추가한 대조군 대비 누락 변화 {m["path_fn"]-old["path_fn"]:+.1f}건, 오탐 변화 {m["path_fp"]-old["path_fp"]:+.1f}건입니다. 기존36 대비 누락·오탐이 모두 줄어든 반복은{s["both_fn_fp_lower"]}/10, 기존 병적 정답 보호와 오탐 감소를 동시에 충족한 반복은{s["strict_goal_repeats"]}/10입니다. 기존 모델은 교체하지 않았습니다.</p>')
    body+=['<h2>남은 검출 한계</h2><ul><li>기준선의 안정 구간이 부족하면 수정 기준선도 결측으로 남습니다. 1156의 일부 구간처럼 기존 검출이 있던 곳을 새 검출이 확정하지 못하는 경우도 있어 모든 사건이 개선됐다고 할 수 없습니다.</li><li>1064의 UC에 있는 사각형 모양의 평탄한 봉우리처럼 장치 변화/인공 신호일 가능성이 있는 형태가 새 수축 후보에 여전히 포함됩니다. 수축 후보를 임상 수축 정답으로 취급하지 않습니다.</li><li>새 사건 시간은 하강 시작~지속 회복, 기존 시간은15bpm 이상 떨어진 핵심 구간입니다. 두 시간의 증가를 모두 검출 오류 수정으로 해석하면 안 됩니다.</li><li>전문가 제공 정답은30분 전체의 정상/의심/병적 분류이며 기저선·감속·회복의 위치 정답은 없습니다. 사건 검출 민감도·정밀도는 산출할 수 없습니다. 특히 의심 정답 파형에도 깊은 하강이 있어 사건을 더 잘 잡는 것과 병적 분류 오탐을 줄이는 것은 같은 문제가 아닙니다.</li></ul><h2>점검8건의 전후 파형</h2><p>주황: 기존 기준선, 파랑: 수정 기준선, 빨간 음영: 기존 핵심 구간, 파란 음영: 수정 사건 구간, 초록 선: 사건 중 고정 기준, 초록 점:10초 지속 회복, 점선:관측 제한으로 종료. 아래 UC의 초록 점은 수축 후보입니다.</p>']
    for rid in selected:
        r=next(v for v in selected_da if int(v['record_id'])==rid);change=next(v for v in changes if v['record_id']==rid and v['method']=='revised_detector48');body.append(f'<h3>CTU {rid}</h3><p>기존 사건 {r["old_events"]}개 → 수정 {r["new_events"]}개; 회복 관측 제한 {r["new_right_censored"]}개. 수정 모델의 병적 예측 {change["path_calls"]}/10회.</p><a href="plots/{rid}_comparison.png"><img src="plots/{rid}_comparison.png" style="width:100%"></a>')
    body.append('<h2>분할별 결과</h2><table><tr><th>시드</th><th>방법</th><th>정확도</th><th>누락</th><th>오탐</th><th>추가 누락</th></tr>')
    for r in rows:
        if r['subset']=='methods':body.append(f'<tr><td>{r["seed"]}</td><td>{labels[r["method"]]}</td><td>{r["accuracy"]:.2%}</td><td>{r["path_fn"]}</td><td>{r["path_fp"]}</td><td>{r["additional_misses"]}</td></tr>')
    body.append('</table><h2>재현성</h2><p>100개 GPU TabICL 학습 문맥을 저장하고 모두 재로딩했습니다. 고정 사전학습 가중치에 학습 자료와 전처리를 적합하는 방식이며 신경망 가중치 경사학습은 아닙니다. '+f'재로딩 최대 확률 차이 {audit["max_reload_difference"]:.3g}.'+' 원본36 특징·정답·기록 분할은 유지했습니다. 코드, 특징, 사건별 위치, 구간별 예측, 기록별 변화, 소스 해시를 함께 저장했습니다.</p><h2>방법 참고</h2><p><a href="https://obgyn.onlinelibrary.wiley.com/doi/full/10.1016/j.ijgo.2015.06.020">FIGO2015 CTG 합의문</a>의 안정된 기저선과 감속·회복 구분 개념을 참고했습니다. 이번10초 회복·강건 추정·관측 제한 규칙은 자체 연구 구현이며 FIGO 규칙의 검증된 자동 구현이 아닙니다.</p>')
    (OUT/'REPORT.html').write_text('<html lang="ko"><meta charset="utf-8"><title>CTU 검출 점검 및 재평가</title><style>body{font:16px/1.7 sans-serif;max-width:1200px;margin:40px auto;padding:20px;color:#243047}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border:1px solid #cbd5e1;text-align:right}td:first-child{text-align:left}th{background:#e9f1f8}</style>'+''.join(body)+'</html>',encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
