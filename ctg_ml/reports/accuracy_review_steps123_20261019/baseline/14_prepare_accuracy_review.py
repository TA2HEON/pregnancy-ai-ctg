"""Freeze baseline and prepare a read-only source/label/feature review packet."""
import csv
import html
import json
import os
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from ctg.data import load_config, load_dataset, read_record, step2_bounds, preprocess, annotation_votes, consensus, sha256, write_json, write_csv
from ctg.features import extract_features, runs

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'reports/accuracy_review_steps123_20261019'
RUN = ROOT / 'runs/tabiclv2_finetune_cpu_20261019'
os.environ['MPLCONFIGDIR'] = str(ROOT / 'artifacts/matplotlib-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(rows, columns):
    return '<table><tr>' + ''.join('<th>'+html.escape(label)+'</th>' for _, label in columns) + '</tr>' + ''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(key, '')))+'</td>' for key, _ in columns)+'</tr>' for r in rows) + '</table>'


def main():
    if OUT.exists():
        raise FileExistsError('Use a new review directory; frozen packets are not overwritten.')
    OUT.mkdir(parents=True)
    (OUT/'baseline').mkdir()
    (OUT/'plots').mkdir()
    cfg = load_config(ROOT/'config.json')
    data, summary = load_dataset(cfg)
    ids = list(map(int, data['record_ids']))
    lookup = {rid:i for i,rid in enumerate(ids)}
    pred = read_csv(RUN/'finetuned_oof_predictions.csv')
    assert len(pred)==len(ids)==468 and len({int(r['record_id']) for r in pred})==468
    pmap = {int(r['record_id']):r for r in pred}
    assert set(pmap)==set(ids)
    protocol = json.loads((RUN/'protocol.json').read_text(encoding='utf-8'))
    cache_path = ROOT/'runs/broad_nested_local_v1/features.npz'
    assert sha256(cache_path)==protocol['feature_cache_sha256']
    cache = np.load(cache_path)
    source_protocol = json.loads((ROOT/'runs/broad_nested_local_v1/protocol.json').read_text(encoding='utf-8'))
    names = source_protocol['feature_names']['all34']
    np.testing.assert_array_equal(cache['record_ids'], data['record_ids'])
    votes = annotation_votes(cfg['annotations_path'], 'first', 2)
    manifest = {int(r['record_id']):r for r in read_csv(ROOT/'artifacts/step2_plurality/manifest.csv')}
    originals = read_csv(Path(cfg['annotations_path']))
    expert_rows = {}
    for row in originals:
        expert_rows.setdefault((int(row['rec_id']), int(row['expert_id'])), []).append(int(row['eval_step2']))
    rows, feature_rows = [], []
    max_feature_delta = 0.
    with zipfile.ZipFile(cfg['zip_path']) as archive:
        for rid in ids:
            i=lookup[rid]; pr=pmap[rid]; v=votes[rid]
            label,reason=consensus(v,'plurality',5)
            assert reason=='included' and label==int(data['y'][i])
            assert int(pr['true_class'])==int(label!=0)
            fold=int(pr['fold']); split=protocol['folds'][fold-1]
            assert rid in split['test'] and rid not in split['train'] and rid not in split['validation']
            assert not (set(split['test']) & (set(split['train']) | set(split['validation'])))
            assert set(split['test']) | set(split['train']) | set(split['validation']) == set(ids)
            raw,meta=read_record(archive,rid)
            a,b,source=step2_bounds(len(raw),meta['Pos. II.st.'])
            m=manifest[rid]
            assert (a,b,source)==(int(m['start_sample']),int(m['end_sample']),m['boundary_source'])
            x,quality=preprocess(raw[a:b])
            np.testing.assert_array_equal(x,data['x'][i])
            fv,fn=extract_features(x)
            assert fn==names
            np.testing.assert_allclose(fv,cache['all34'][i],rtol=1e-6,atol=1e-6,equal_nan=True)
            cols=[names.index(n) for n in protocol['feature_names']]
            np.testing.assert_allclose(fv[cols],cache['no_event26'][i],rtol=1e-6,atol=1e-6,equal_nan=True)
            max_feature_delta=max(max_feature_delta,float(np.nanmax(np.abs(fv-cache['all34'][i]))))
            nv=v.get(1,0); rv=v.get(2,0)+v.get(3,0); total=nv+rv
            score=float(pr['review_score']); predicted=int(pr['predicted_class'])
            assert np.isfinite(score) and 0<=score<=1 and predicted==int(score>=.5)
            valid=x[2]>0; ucvalid=x[3]>0
            valid_seconds=valid.reshape(-1,4).all(axis=1)
            row=dict(record_id=rid,fold=fold,original_class=label,true_class=int(label!=0),predicted_class=predicted,review_score=score,
                wrong=predicted!=int(label!=0),normal_votes=nv,suspicious_votes=v.get(2,0),pathological_votes=v.get(3,0),valid_experts=total,
                binary_support=(nv if label==0 else rv)/total,alternative_binary_label='tie' if nv==rv else int(rv>nv),
                policy_conflict=(nv!=rv and int(rv>nv)!=int(label!=0)),binary_tie=nv==rv,
                start_sample=a,end_sample=b,start_minutes=a/240,end_minutes=b/240,boundary_source=source,
                fhr_valid_fraction=quality['fhr_valid_fraction'],uc_valid_fraction=quality['uc_valid_fraction'],
                longest_fhr_gap_seconds=max([e-s for s,e in runs(~valid)] or [0])/4,
                uc_zero_fraction=float(np.mean(raw[a:b,1]==0)),
                fhr_low_positive_samples=int(np.sum((raw[a:b,0]>0)&(raw[a:b,0]<50))),
                partial_second_valid_samples_dropped=int(valid.sum()-4*valid_seconds.sum()),
                missing_current_features=int(np.isnan(fv[cols]).sum()),
                waveform_exact_match=True,feature_match=True,
                repeat_disagreement_experts=sum(len(set(expert_rows.get((rid,e),[])))>1 for e in range(1,10)))
            rows.append(row)
            feature_rows.append(dict(record_id=rid,**{n:float(val) for n,val in zip(fn,fv)}))
            if len(rows)%100==0: print(f'Validated {len(rows)}/468',flush=True)
    byid={r['record_id']:r for r in rows}
    errors=[r for r in rows if r['wrong'] and r['binary_support']>=.8]
    policies=[r for r in rows if r['policy_conflict'] or r['binary_tie']]
    assert len(errors)==14 and len(policies)==13
    # Descriptive controls, matched without replacement by class and quality.
    controls=[]; used=set(); pairs=[]
    for r in sorted(errors,key=lambda r:r['record_id']):
        candidates=[c for c in rows if not c['wrong'] and c['binary_support']>=.8 and c['original_class']==r['original_class'] and c['record_id'] not in used]
        c=min(candidates,key=lambda c:(abs(c['fhr_valid_fraction']-r['fhr_valid_fraction'])+abs(c['uc_valid_fraction']-r['uc_valid_fraction']),c['record_id']))
        controls.append(c);used.add(c['record_id'])
        pairs.append(dict(error_id=r['record_id'],control_id=c['record_id'],original_class=r['original_class'],fhr_valid_difference=abs(c['fhr_valid_fraction']-r['fhr_valid_fraction']),uc_valid_difference=abs(c['uc_valid_fraction']-r['uc_valid_fraction'])))
    write_csv(OUT/'all_468_checks.csv',rows)
    write_csv(OUT/'features_34_recomputed.csv',feature_rows)
    write_csv(OUT/'matched_controls_14.csv',pairs)
    review=[]
    for r in policies:
        rr={k:r[k] for k in ['record_id','normal_votes','suspicious_votes','pathological_votes','true_class','alternative_binary_label','policy_conflict','binary_tie']}
        rr.update({f'expert_{e}_step2_all_rows':' / '.join(map(str,expert_rows.get((r['record_id'],e),[]))) for e in range(1,10)})
        rr.update(reviewer='',review_date='',agreed_policy='',tie_handling='',repeat_handling='',clinical_notes='',status='교수님 검토 대기')
        review.append(rr)
    write_csv(OUT/'professor_label_review_13.csv',review)
    write_csv(OUT/'high_agreement_errors_14.csv',[dict(r,reviewer='',alignment_review='',waveform_review='',feature_review='',notes='',status='기술 재현 통과 / 임상 검토 대기') for r in errors])
    # Snapshot predictions, rules, split assignments and selection evidence.
    files=[RUN/f for f in ['finetuned_oof_predictions.csv','pretrained_oof_predictions.csv','results.json','protocol.json','selection_lock.json','audit.json','environment.json']]
    files += [ROOT/'config.json',ROOT/'artifacts/step2_plurality/manifest.csv',ROOT/'artifacts/step2_plurality/dataset_summary.json',Path(cfg['annotations_path']),ROOT/'ctg/data.py',ROOT/'ctg/features.py',ROOT/'finetune_tabicl_local.py',Path(__file__)]
    for fold in range(1,6):
        files += [RUN/f'fold_{fold}'/f for f in ['selection.json','history.json']]
    hashes=[]
    for idx,path in enumerate(files):
        dest=OUT/'baseline'/f'{idx:02d}_{path.name}'
        shutil.copy2(path,dest)
        assert sha256(path)==sha256(dest)
        hashes.append(dict(source=str(path),snapshot=str(dest.relative_to(OUT)),sha256=sha256(dest)))
    # Large model/data artifacts remain in place and are frozen by a content manifest.
    for path in [Path(cfg['zip_path']),ROOT/'artifacts/step2_plurality/dataset.npz',cache_path,*sorted(RUN.glob('fold_*/*.ckpt')),*sorted(RUN.glob('fold_*/*.pkl'))]:
        hashes.append(dict(source=str(path),snapshot=None,sha256=sha256(path)))
    y=[r['true_class'] for r in rows]; yp=[r['predicted_class'] for r in rows]
    cm=confusion_matrix(y,yp).tolist()
    metrics=dict(n=468,correct=sum(a==b for a,b in zip(y,yp)),accuracy=accuracy_score(y,yp),confusion_matrix=cm,review_recall=cm[1][1]/sum(cm[1]),normal_fpr=cm[0][1]/sum(cm[0]),roc_auc=roc_auc_score(y,[r['review_score'] for r in rows]))
    previous=json.loads((RUN/'results.json').read_text())['finetuned']
    for key in ['accuracy','review_recall','normal_fpr','roc_auc']: assert abs(metrics[key]-previous[key])<1e-12
    write_json(OUT/'baseline_lock.json',dict(date='2026-10-19 Asia/Seoul',status='Frozen comparison baseline; not independent external validation',metrics=metrics,threshold=.5,feature_group='no_event26',label_rule='Step2, first CSV row per expert, unique 3-class plurality, minimum 5 valid experts, then binary merge',source_manifest=hashes))
    findings=dict(all_records=468,raw_input_exact_matches=468,feature_cache_matches=468,max_feature_delta=max_feature_delta,label_matches=468,fold_membership_matches=468,policy_conflicts=sum(r['policy_conflict'] for r in rows),binary_ties=sum(r['binary_tie'] for r in rows),high_agreement_errors=14,controls=14,boundary_sources=dict(Counter(r['boundary_source'] for r in rows)),error_boundary_sources=dict(Counter(r['boundary_source'] for r in errors)),errors_with_partial_second_loss=sum(r['partial_second_valid_samples_dropped']>0 for r in errors),errors_with_missing_features=sum(r['missing_current_features']>0 for r in errors),errors_with_low_positive_fhr=sum(r['fhr_low_positive_samples']>0 for r in errors),errors_with_repeat_disagreement=sum(r['repeat_disagreement_experts']>0 for r in errors),clinical_alignment_confirmed=False,no_training=True,no_label_changes=True)
    write_json(OUT/'technical_audit.json',findings)
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10})
    selected={r['record_id'] for r in errors+controls+policies}
    for rid in sorted(selected):
        r=byid[rid]; x=data['x'][lookup[rid]]
        t=np.arange(7200)/240
        f=np.where(x[2]>0,x[0]*50+140,np.nan); u=np.where(x[3]>0,x[1]*100,np.nan)
        fig,axs=plt.subplots(3,1,figsize=(14,7),sharex=True,gridspec_kw={'height_ratios':[3,2,1]},layout='constrained')
        axs[0].plot(t,f,lw=.6);axs[0].set(ylabel='FHR (bpm)',ylim=(0,255))
        axs[0].axhline(np.nanmedian(f),ls='--',color='#b96729',label='30분 전체 중앙값 (임상 기준선 아님)');axs[0].legend(loc='lower right')
        axs[1].plot(t,u,lw=.6,color='#b96729');axs[1].set(ylabel='UC (원자료 단위)',ylim=(-5,205))
        axs[2].plot(t,x[2],lw=.6,label='FHR');axs[2].plot(t,x[3]+1.2,lw=.6,label='UC');axs[2].set(yticks=[0,1,1.2,2.2],yticklabels=['무효','유효','무효','유효'],xlabel='입력 구간 내 시간 (분)');axs[2].legend(loc='right')
        for ax in axs:ax.grid(alpha=.2)
        fig.suptitle(f"ID {rid} · 원본 {r['start_minutes']:.2f}–{r['end_minutes']:.2f}분 · {r['boundary_source']}\n원본 → 전처리 배열 완전 일치 · 결측은 연결하지 않음 · 진단 판정용 그림 아님")
        fig.savefig(OUT/'plots'/f'{rid}.png',dpi=125);plt.close(fig)
    cols=[('record_id','ID'),('normal_votes','정상 표'),('suspicious_votes','의심 표'),('pathological_votes','병적 표'),('true_class','현 이진 라벨'),('alternative_binary_label','이진 다수결')]
    sections=[]
    for pair in pairs:
        r=byid[pair['error_id']]; c=byid[pair['control_id']]
        brief=[{**q,'fhr_valid_fraction':f"{q['fhr_valid_fraction']:.1%}",'review_score':f"{q['review_score']:.3f}"} for q in [r,c]]
        sections.append(f"<section><h3>오답 {r['record_id']} / 정답 비교 {c['record_id']}</h3>"+table(brief,[('record_id','ID'),('true_class','기준 라벨'),('review_score','확인 필요 점수'),('fhr_valid_fraction','FHR 유효'),('longest_fhr_gap_seconds','최장 결측(초)'),('partial_second_valid_samples_dropped','1초 집계에서 제외되는 유효 표본'),('missing_current_features','결측 특징 수')])+f"<img loading='lazy' src='plots/{r['record_id']}.png'><details><summary>정답 비교 파형 {c['record_id']}</summary><img loading='lazy' src='plots/{c['record_id']}.png'></details><p>검토란: 구간 일치 / 중요한 파형 변화 / 현재 특징에 표현되는가 / 추가 확인 사항 — 미작성</p></section>")
    doc='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>CTG 정확도 개선 준비 · 1–3단계</title><style>body{max-width:1150px;margin:30px auto;padding:20px;background:#f3f6fa;color:#20354b;font:16px/1.7 'Malgun Gothic',sans-serif}section{background:white;padding:24px;margin:20px 0;border-radius:12px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}img{width:100%}a{color:#006799}summary{cursor:pointer}h1{font-size:28px}</style>
    <h1>CTG 정확도 개선 준비 · 1–3단계</h1><p>2026-10-19 · 추가 학습 없이 원본 재대조 · 교수님 검토 자료</p>
    <section><h2>1. 비교 기준 고정 완료</h2><p>미세조정 TabICLv2: 378/468 정답, 정확도 80.77%, 확인 필요 재현율 83.81%, 정상 오탐률 23.68%. 임계값 0.5, 특징 no_event26, 기존 5분할과 라벨 유지. 기존에 반복 확인한 내부 코호트의 비교 기준이며 새 독립 검증 결과가 아닙니다.</p><p>작은 근거 파일은 baseline 폴더에 복사했고, 모델·원본 ZIP·입력 배열은 SHA-256으로 참조 고정했습니다. 파일 시스템의 쓰기 금지나 별도 백업을 뜻하지 않습니다.</p><p><a href="baseline_lock.json">기준 결과와 파일 해시</a> · <a href="technical_audit.json">기술 점검 결과</a></p></section>
    <section><h2>2. 라벨 집계 검토 준비 완료 · 정책 확정 대기</h2><p>0=정상, 1=확인 필요. 기존 규칙은 전문가별 CSV 첫 행 → 3분류 유일 최다 득표 → 의심·병적 통합입니다. 아래 11건은 이진 다수결과 충돌하고, 2건은 이진 투표 동률입니다. 원본 오류로 단정하거나 라벨을 수정하지 않았습니다.</p>'''+table(review,cols)+'''<p>교수님께 결정받을 항목: ① 3분류 판독 재현 후 이진화와 직접 이진 다수결 중 연구 목표에 맞는 규칙 ② 이진 동률 처리 ③ 반복 판독 처리 ④ 투표 비율을 학습 목표로 사용할지. 결정은 기록별 모델 정오를 보며 바꾸기보다 전체에 적용할 규칙으로 남겨야 합니다.</p><p><a href="professor_label_review_13.csv">13건 검토표: 전문가별 원본 표·결정·서명란</a></p><details><summary>13건 파형 보기</summary>'''+''.join(f"<h3>ID {r['record_id']}</h3><img loading='lazy' src='plots/{r['record_id']}.png'>" for r in policies)+'''</details></section>
    <section><h2>3. 입력·특징 기술 대조 완료 · 임상 해석 대기</h2><p>468건 전체에서 원본 ZIP으로 30분 입력을 다시 만들었으며 저장 입력과 완전히 일치했습니다. 라벨, 분할 소속, 34개 특징 재계산 및 현재 사용하는 26개 특징의 캐시도 대조했습니다. 이것은 구현 재현성 확인이며, 전처리 설계의 임상적 적절성을 입증하지 않습니다.</p>
    <p>원 저자 설명은 step 2를 분만 1기 종료에 가까운 30분 창으로 설명합니다. 현재 코드는 Pos. II.st.를 종료점으로 쓰고 -1이면 기록 종료점을 사용합니다. 아래의 개별 원본 좌표는 재현했지만, 전문가에게 실제 표시된 화면 로그는 확보하지 못했으므로 화면과의 완전 일치는 미확정입니다. <a href="https://people.ciirc.cvut.cz/~spilkjir/data.html">원 저자 데이터 설명</a></p>
    <p>같은 설명에는 전문가에게 기본 임상정보도 제공했다고 나옵니다. 현재 모델은 파형 특징만 사용하므로 정보 조건 차이는 추가 확인 대상입니다. 출생 후 결과를 입력에 추가하는 근거로 사용하면 안 됩니다.</p>
    <p><b>확인된 설계상 검토점:</b> 현재 모델은 상승·하강 이벤트 8개를 사용하지 않습니다. UC 피크 수와 시차 0/30/60초 상관은 사용합니다. 1초 집계는 4개 표본이 모두 유효할 때만 사용하므로 일부 유효 표본도 제외됩니다. UC 0은 창 전체가 0인 경우 외에는 유효하며, 낮은 양수 FHR도 현재 필터에서 유효할 수 있습니다. 이들은 설계 선택이며 오답 원인으로 입증된 것은 아닙니다.</p>
    <p>정답 비교 14건은 같은 원래 분류·전문가 지지 ≥80% 안에서 FHR/UC 유효 비율의 절대차 합이 가장 작은 기록을 중복 없이 선택했습니다. 동률은 ID 순입니다. 대표 표본이나 인과 비교가 아닙니다.</p><p><a href="high_agreement_errors_14.csv">오답 14건 점검표</a> · <a href="matched_controls_14.csv">정답 비교 짝</a> · <a href="all_468_checks.csv">전체 468건 기술 점검</a> · <a href="features_34_recomputed.csv">재계산 특징</a></p></section>'''+''.join(sections)+'''<section><h2>다음 단계로 넘길 조건</h2><p>라벨 정책과 동률·반복 판독 처리에 대한 교수님 결정을 기록하고, 14건의 구간·파형 검토를 완료합니다. 그 뒤 기존 입력을 고정한 투표 비율 학습 실험을 별도 설계합니다. 이번 작업에서는 재학습·라벨 수정·기록 제외·외부 전송을 하지 않았습니다.</p></section></html>'''
    (OUT/'REPORT.html').write_text(doc,encoding='utf-8')
    for item in hashes:
        assert sha256(item['source'])==item['sha256'], item['source']
    write_json(OUT/'verification.json',dict(source_hashes_unchanged=True,snapshot_count=len(files),waveform_plots=len(selected),metrics_recomputed=True,all_assertions_passed=True))
    print(json.dumps(dict(output=str(OUT),metrics=metrics,findings=findings),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
