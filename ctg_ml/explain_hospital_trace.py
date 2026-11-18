"""Paired-window feature sensitivity, not clinical diagnosis or causal attribution."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import json,gc
from pathlib import Path
import numpy as np
import openpyxl
import torch
from threadpoolctl import threadpool_limits
from tabicl import TabICLClassifier
from ctg.data import sha256,write_json,write_csv,preprocess
from ctg.features import extract_features
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'reports/hospital_trace_rolling_20261019'
OUT=BASE/'explanation'
RUN=ROOT/'runs/tabiclv2_finetune_cpu_20261019'

def main():
    OUT.mkdir(exist_ok=False)
    meta=json.loads((BASE/'summary.json').read_text(encoding='utf-8'))
    protocol=json.loads((RUN/'protocol.json').read_text(encoding='utf-8'));names=protocol['feature_names']
    data=np.load(BASE/'inference_inputs.npz');early=data['features'][0];late=data['features'][-1]
    groups={
      'FHR 수준·분포':[n for n in names if n.startswith('fhr_p') or n in ['fhr_std','fhr_fraction_below_110','fhr_fraction_above_160']],
      'FHR 시간변화':[n for n in names if n in ['fhr_successive_difference_rms','fhr_median_minute_p90_range','fhr_minute_median_slope']],
      '결측·유효 비율':[n for n in names if 'valid_fraction' in n or 'longest_invalid' in n],
      'UC 통계·피크':[n for n in names if n.startswith('uc_') and 'valid_fraction' not in n and 'longest_invalid' not in n],
      'FHR와 UC 상관':[n for n in names if n.startswith('fhr_uc_correlation')]
    }
    assert sorted(sum(groups.values(),[]))==sorted(names)
    queries=[early.copy(),late.copy()];cases=[]
    for kind,items in [('single',{n:[n] for n in names}),('group',groups)]:
        for label,features in items.items():
            ix=[names.index(n) for n in features]
            q=early.copy();q[ix]=late[ix];queries.append(q)
            q=late.copy();q[ix]=early[ix];queries.append(q)
            cases.append(dict(kind=kind,feature=label,columns=features,early_index=len(queries)-2,late_index=len(queries)-1))
    x=np.array(queries);scores=np.zeros((len(x),5));disable_network();torch.set_num_threads(8)
    with threadpool_limits(limits=8):
        for k in range(1,6):
            print(f'Sensitivity fold {k}/5: {len(x)} inputs',flush=True)
            m=TabICLClassifier.load(RUN/f'fold_{k}'/'finetuned.pkl',device='cpu')
            scores[:,k-1]=m.predict_proba(x)[:,1]
            del m;gc.collect()
    np.testing.assert_allclose(scores[0],data['scores'][0],atol=1e-6,rtol=0)
    np.testing.assert_allclose(scores[1],data['scores'][-1],atol=1e-6,rtol=0)
    p=scores.mean(axis=1);rows=[]
    for c in cases:
        rows.append(dict(kind=c['kind'],feature=c['feature'],early_value=float(early[names.index(c['feature'])]) if c['kind']=='single' else '',late_value=float(late[names.index(c['feature'])]) if c['kind']=='single' else '',early_original=float(p[0]),early_with_late_feature=float(p[c['early_index']]),early_score_change=float(p[c['early_index']]-p[0]),late_original=float(p[1]),late_with_early_feature=float(p[c['late_index']]),late_score_change=float(p[c['late_index']]-p[1]),early_change_min=float((scores[c['early_index']]-scores[0]).min()),early_change_max=float((scores[c['early_index']]-scores[0]).max())))
    write_csv(OUT/'feature_sensitivity.csv',rows)
    source=Path(meta['source']);assert sha256(source)==meta['source_sha256']
    w=openpyxl.load_workbook(source,read_only=True,data_only=True);v=np.array(list(w['Trace'].iter_rows(min_row=20,values_only=True)),dtype=float);w.close()
    raw=v[:,[1,8]].astype(np.float32)
    intervals=[]
    for label,a,b in [('앞 구간',0,7200),('뒤 구간',len(raw)-7200,len(raw))]:
        xx,q=preprocess(raw[a:b]);fv,fn=extract_features(xx)
        np.testing.assert_allclose(fv[[fn.index(n) for n in names]],early if a==0 else late,equal_nan=True)
        valid=xx[2]>0;f=raw[a:b,0]
        intervals.append(dict(window=label,start_seconds=a/4,end_seconds=b/4,valid_seconds=float(valid.sum()/4),below110_valid_seconds=float(((f<110)&valid).sum()/4),yellow_fraction=float(np.mean(v[a:b,3]==1)),red_fraction=float(np.mean(v[a:b,3]==0))))
    write_json(OUT/'window_details.json',intervals)
    os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axs=plt.subplots(2,2,figsize=(15,7),sharey='row',layout='constrained')
    for j,r in enumerate(intervals):
        a=int(r['start_seconds']*4);b=int(r['end_seconds']*4);f=raw[a:b,0];u=raw[a:b,1];t=np.arange(a,b)/240
        axs[0,j].plot(t,np.where(f>0,f,np.nan),lw=.6)
        axs[0,j].axhline(110,color='#b65b3f',ls='--',lw=1,label='모델 특징 계산 기준 110 (단독 진단 기준 아님)')
        axs[0,j].set(title=f"{r['window']} {a/240:.2f}–{b/240:.2f}분 · 점수 {p[j]:.3f}",ylim=(50,200),ylabel='FHR (bpm)');axs[0,j].legend(fontsize=8)
        axs[1,j].plot(t,u,color='#a47830',lw=.6);axs[1,j].set(ylabel='TOCO (장비 출력)',xlabel='측정 시작 후 시간 (분)',ylim=(0,120))
        for ax in axs[:,j]:ax.grid(alpha=.2)
    fig.savefig(OUT/'window_comparison.png',dpi=130);plt.close(fig)
    def table(rr):
        return '<table><tr><th>특징</th><th>앞 값</th><th>뒤 값</th><th>앞에 뒤 특징 대입 후 점수</th><th>뒤에 앞 특징 대입 후 점수</th></tr>'+''.join(f"<tr><td>{r['feature']}</td><td>{r['early_value']}</td><td>{r['late_value']}</td><td>{r['early_with_late_feature']:.3f}</td><td>{r['late_with_early_feature']:.3f}</td></tr>" for r in rr)+'</table>'
    doc=f'''<!doctype html><meta charset="utf-8"><title>앞·뒤 판정 차이 점검</title><style>body{{max-width:1150px;margin:30px auto;padding:20px;font:16px/1.7 'Malgun Gothic',sans-serif;color:#20354b}}img{{width:100%}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}section{{margin:28px 0}}a{{color:#00768a}}</style><h1>앞·뒤 구간의 판정 차이</h1><p>0–30분과 33분 35초–63분 35초를 비교했습니다. 같은 저장 모델 5개의 점수를 평균했습니다. 원래 점수 {p[0]:.3f}, {p[1]:.3f}를 재현했습니다.</p><img src="window_comparison.png"><section><h2>방법과 해석 범위</h2><p>모델은 파형 이미지를 직접 보지 않고 26개 수치 특징을 입력받습니다. 앞 구간의 특징 하나 또는 묶음을 뒤 구간 값으로 바꾸고, 반대 방향도 계산했습니다. 이는 특징 대입에 대한 민감도 실험이며 실제로 관측한 새로운 파형이 아닙니다. 특징 간 상관을 깨뜨릴 수 있고 인과관계·임상 진단·정확한 기여도 분해를 의미하지 않습니다. 변화량은 더할 수 없습니다.</p><p>110 미만 비율은 현재 구현에 들어 있는 수치 특징입니다. 이 파일의 낮은 수치가 실제 태아 심박 변화인지 측정 오류나 다른 신호인지 이 분석만으로 판단하지 않습니다. SIG1·MHR·COIN은 현재 모델 입력에 없습니다.</p></section><section><h2>특징 묶음 교체</h2>{table([r for r in rows if r['kind']=='group'])}</section><section><h2>개별 특징 교체</h2>{table(sorted([r for r in rows if r['kind']=='single'],key=lambda r:r['early_score_change']))}</section><p><a href="feature_sensitivity.csv">전체 민감도 결과</a> · <a href="window_details.json">원본 구간 통계</a> · <a href="../REPORT.html">전체 시간별 결과</a></p>'''
    (OUT/'REPORT.html').write_text(doc,encoding='utf-8')
    assert not NETWORK_ATTEMPTS and sha256(source)==meta['source_sha256']
    for item in meta['models']:assert sha256(item['path'])==item['sha256']
    write_json(OUT/'verification.json',dict(original_scores_reproduced=True,features_recomputed_from_source=True,source_and_models_unchanged=True,queries=len(x),models=5,outbound_attempts=0))
    print(json.dumps(dict(windows=intervals,groups=[r for r in rows if r['kind']=='group'],top=sorted([r for r in rows if r['kind']=='single'],key=lambda r:r['early_score_change'])[:8]),ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
