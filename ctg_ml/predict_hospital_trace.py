"""Offline rolling inference of a supplied hospital export; no training."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
import gc
import json
from pathlib import Path
import numpy as np
import openpyxl
import torch
from tabicl import TabICLClassifier
from threadpoolctl import threadpool_limits
from ctg.data import preprocess, sha256, write_json, write_csv
from ctg.features import extract_features
from evaluate_tabicl_local import disable_network, NETWORK_ATTEMPTS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports/hospital_trace_rolling_20261019'
SOURCE=Path('C:/Users/user/Desktop/Trace+raw+data.xlsx')
RUN=ROOT/'runs/tabiclv2_finetune_cpu_20261019'

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    source_hash=sha256(SOURCE)
    w=openpyxl.load_workbook(SOURCE,read_only=True,data_only=True)
    sheet=w['Trace']; header=[c.value for c in sheet[19]]
    values=np.array(list(sheet.iter_rows(min_row=20,values_only=True)),dtype=float)
    assert values.shape==(15260,20)
    assert np.all(values[:,header.index('TM')]==250), 'Nonuniform sampling requires explicit handling'
    raw=values[:,[header.index('FHR1'),header.index('TOCO')]].astype(np.float32)
    sig=values[:,header.index('SIG1')]
    w.close()
    protocol=json.loads((RUN/'protocol.json').read_text(encoding='utf-8'))
    lock=json.loads((RUN/'selection_lock.json').read_text())
    paths=[RUN/f'fold_{k}'/f for k in range(1,6) for f in ['finetuned.pkl','selected_weights.ckpt']]
    for p in paths: assert sha256(p)==lock[str(p.relative_to(RUN))]
    ends=list(range(7200,len(raw)+1,240))
    if ends[-1]!=len(raw):ends.append(len(raw))
    features=[]; rows=[]
    for b in ends:
        a=b-7200;x,q=preprocess(raw[a:b]);fv,names=extract_features(x)
        features.append(fv[[names.index(n) for n in protocol['feature_names']]])
        rows.append(dict(start_seconds=a/4,end_seconds=b/4,fhr_valid_fraction=q['fhr_valid_fraction'],uc_valid_fraction=q['uc_valid_fraction'],green_fraction=float(np.mean(sig[a:b]==2)),yellow_fraction=float(np.mean(sig[a:b]==1)),red_fraction=float(np.mean(sig[a:b]==0)),eligible=q['fhr_valid_fraction']>=.5 and q['uc_valid_fraction']>=.5))
    x=np.array(features,dtype=np.float32);eligible=np.array([r['eligible'] for r in rows]);scores=np.full((len(rows),5),np.nan)
    disable_network();torch.set_num_threads(8)
    with threadpool_limits(limits=8):
        for k in range(1,6):
            print(f'Loading and predicting fold {k}/5, {eligible.sum()} windows',flush=True)
            m=TabICLClassifier.load(RUN/f'fold_{k}'/'finetuned.pkl',device='cpu')
            assert m.classes_.tolist()==[0,1] and m.allow_auto_download is False
            scores[eligible,k-1]=m.predict_proba(x[eligible])[:,1]
            del m;gc.collect()
            print(f'Completed fold {k}/5',flush=True)
    for i,r in enumerate(rows):
        if r['eligible']:
            p=scores[i];assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
            r.update(score=float(p.mean()),minimum=float(p.min()),maximum=float(p.max()),review_votes=int((p>=.5).sum()),result='확인 필요' if p.mean()>=.5 else '정상')
            r.update({f'fold_{k+1}_score':float(p[k]) for k in range(5)})
        else:r.update(score=None,minimum=None,maximum=None,review_votes=None,result='신호 품질 부족',**{f'fold_{k+1}_score':None for k in range(5)})
    assert sha256(SOURCE)==source_hash and not NETWORK_ATTEMPTS
    for p in paths:assert sha256(p)==lock[str(p.relative_to(RUN))]
    write_csv(OUT/'predictions.csv',rows)
    np.savez_compressed(OUT/'inference_inputs.npz',features=x,end_samples=np.array(ends),scores=scores)
    summary=dict(windows=len(rows),normal=sum(r['result']=='정상' for r in rows),review=sum(r['result']=='확인 필요' for r in rows),insufficient=sum(not r['eligible'] for r in rows),score_min=min(r['score'] for r in rows if r['eligible']),score_max=max(r['score'] for r in rows if r['eligible']),source_sha256=source_hash,source=str(SOURCE),models=[dict(path=str(p),sha256=sha256(p)) for p in paths],aggregation='Arithmetic mean of five saved fold models; threshold 0.5; no tuning',sampling='250 ms; 7200 samples per window; 1 minute stride plus final 63:35 endpoint',quality='Original masks preserved; SIG1 summarized only, yellow not removed; quality gate FHR and UC >=50%',limitations='No reference diagnosis. Overlapping windows are not independent patients. Ensemble has no separately measured accuracy. Training used intrapartum step2 windows; clinical context of this file unknown.',no_training=True,no_outbound_connections=True,original_files_unchanged=True)
    write_json(OUT/'summary.json',summary)
    os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axs=plt.subplots(3,1,figsize=(14,9),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[2,1.4,2]})
    t=np.arange(len(raw))/240
    axs[0].plot(t,np.where((raw[:,0]>0)&(raw[:,0]<=250),raw[:,0],np.nan),lw=.55)
    axs[0].set(ylabel='태아 심박수 (bpm)',ylim=(50,210),title='병원 장비 파일 · 최근 30분 기준 모델 결과')
    axs[1].plot(t,raw[:,1],lw=.55,color='#99702b');axs[1].set(ylabel='TOCO (장비 출력)')
    tx=np.array([r['end_seconds']/60 for r in rows]);mean=np.nanmean(scores,axis=1)
    axs[2].fill_between(tx,np.nanmin(scores,axis=1),np.nanmax(scores,axis=1),alpha=.2,label='5개 모델 점수 범위 (신뢰구간 아님)')
    axs[2].plot(tx,mean,'o-',ms=3,label='5개 모델 평균');axs[2].axhline(.5,color='#b64e35',ls='--',label='판정 기준 0.5')
    axs[2].axvspan(0,30,color='gray',alpha=.1);axs[2].text(4,.85,'30분 입력이 쌓이기 전\n결과 없음')
    axs[2].set(ylabel='확인 필요 점수',xlabel='측정 시작 후 시간 (분) · 각 점은 직전 30분에 대한 결과',ylim=(0,1));axs[2].legend(loc='lower left',fontsize=9)
    for ax in axs:ax.grid(alpha=.2);ax.set_xlim(0,len(raw)/240)
    fig.savefig(OUT/'timeline.png',dpi=140);plt.close(fig)
    def tm(s):return f'{int(s)//60}:{int(s)%60:02d}'
    table=''.join(f"<tr><td>{tm(r['end_seconds'])}</td><td>{tm(r['start_seconds'])}–{tm(r['end_seconds'])}</td><td>{r['result']}</td><td>{r['score']:.3f}</td><td>{r['minimum']:.3f}–{r['maximum']:.3f}</td><td>{r['review_votes']}/5</td><td>{r['fhr_valid_fraction']:.1%}</td><td>{r['yellow_fraction']:.1%}</td></tr>" if r['eligible'] else f"<tr><td>{tm(r['end_seconds'])}</td><td colspan='7'>신호 품질 부족</td></tr>" for r in rows)
    doc=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>병원 CTG 파일 분석 결과</title><style>body{{max-width:1150px;margin:30px auto;padding:20px;font:16px/1.65 'Malgun Gothic',sans-serif;color:#20354b;background:#f4f6fa}}section{{background:white;padding:22px;margin:18px 0;border-radius:12px}}img{{width:100%}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}th{{position:sticky;top:0;background:#e9eef4}}a{{color:#006a88}}</style>
    <h1>병원 장비 CTG · 30분 이동 구간 분석</h1><section><b>{len(rows)}개 구간: 정상 {summary['normal']} / 확인 필요 {summary['review']} / 품질 부족 {summary['insufficient']}</b><p>확인 필요 점수 범위 {summary['score_min']:.3f}–{summary['score_max']:.3f}. 같은 기록의 겹치는 구간들이며, 환자 수나 정확도가 아닙니다.</p><p>저장된 TabICLv2 5개 분할 모델의 평균, 임계값 0.5. 기존 80.8%는 교차검증 결과이며 이번 평균 모델이나 병원 파일의 정확도가 아닙니다. 의사 판독이 없어 정오 평가는 할 수 없습니다. 출력은 정상/확인 필요의 2분류이며 의심과 병적을 구분하지 않습니다.</p></section>
    <section><img src="timeline.png"><p>위 파형은 원본 FHR1·TOCO입니다. 아래 점수의 시간은 창의 끝이며, 그 순간에 이상이 시작됐다는 의미가 아닙니다. 음영은 모델 간 점수 범위이고 임상적 신뢰구간이 아닙니다.</p></section>
    <section><h2>구간별 실제 계산 결과</h2><p>30:00부터 63:00까지 1분 간격으로 계산하고, 마지막 63:35 시점도 추가했습니다. FHR 값 0은 결측으로 처리했습니다. SIG1의 노랑은 기존 전처리와 동일하게 유지했고 비율을 함께 표시했습니다.</p><table><tr><th>결과 시점</th><th>입력 구간</th><th>모델 판정</th><th>평균 점수</th><th>모델 범위</th><th>확인 필요 모델 수</th><th>FHR 유효</th><th>노랑 신호</th></tr>{table}</table></section>
    <section><h2>해석 조건</h2><p>이 파일의 분만 단계와 전문가 판독 구간은 미확인입니다. 모델은 분만 중 특정 30분 창으로 학습되어 이번 모든 이동 구간에서의 성능이 검증된 것은 아닙니다. 점수는 모델 출력이며 질환 발생 확률로 보정된 값이 아닙니다.</p><p><a href="predictions.csv">구간별 결과 CSV</a> · <a href="summary.json">모델·원본 해시와 실행 조건</a></p><p>추가 학습·원본 수정·품질 정책 변경 없이 로컬 CPU에서 추론했습니다.</p></section></html>'''
    (OUT/'REPORT.html').write_text(doc,encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['windows','normal','review','insufficient','score_min','score_max']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
