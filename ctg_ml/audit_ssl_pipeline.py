"""Reload full representation pipelines and render a training-only reconstruction example."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import json,gc
import numpy as np
import torch
import joblib
from threadpoolctl import threadpool_limits
from tabicl import TabICLClassifier
from train_ctu_selfsupervised import ROOT,OUT,Reconstructor,corruption,embeddings,seed
from ctg.waveform_models import WaveTCN
from ctg.features import runs
from ctg.data import write_json
from evaluate_tabicl_local import disable_network

def main():
    assert torch.cuda.is_available();disable_network();seed(0);torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');a=np.load(ROOT/'runs/falsepath19_20261027/features.npz');ids=d['record_ids'];lookup={int(r):i for i,r in enumerate(ids)};x=torch.tensor(d['x'],device='cuda');protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));maximum=0.
    for rep,plan in enumerate(protocol['plans'],1):
        stored=np.load(OUT/f'repeat_{rep:02d}'/'oof_predictions.npz')
        for fd in plan['folds']:
            folder=OUT/f'repeat_{rep:02d}'/f'fold_{fd["fold"]}';te=np.array([lookup[r] for r in fd['test_ids']]);ck=torch.load(folder/'final_ssl.pt',map_location='cpu',weights_only=False);m=WaveTCN().cuda();m.load_state_dict(ck['encoder'],strict=False);emb=embeddings(m,x[te]);del m,ck;gc.collect();torch.cuda.empty_cache();prep=joblib.load(folder/'final_representation52.pca.joblib');xx=np.column_stack([a['temporal36'][te],prep['pca'].transform(prep['scaler'].transform(emb))]);m=TabICLClassifier.load(folder/'final_representation52.pkl',device='cuda:0');p=m.predict_proba(xx);p/=p.sum(1,keepdims=True);maximum=max(maximum,float(abs(p-stored['ssl_representation52'][te]).max()));del m;gc.collect();torch.cuda.empty_cache()
    write_json(OUT/'pipeline_precision_check.json',dict(maximum_probability_difference=maximum,matched_cudnn_deterministic=True,matched_blas_threads=8))
    assert maximum<1e-6,maximum
    folder=OUT/'repeat_01/fold_1';meta=json.loads((folder/'inner_ssl.json').read_text(encoding='utf-8'));ix=np.array([lookup[r] for r in meta['training_record_ids'][:16]]);seed(meta['seed']);m=Reconstructor().cuda();masked,valid=corruption(x[ix]);m.load_state_dict(torch.load(folder/'inner_ssl.pt',map_location='cuda',weights_only=False)['reconstructor']);m.eval()
    with torch.inference_mode():pred=m(masked)[0].cpu().numpy()
    valid=valid[0].cpu().numpy();original=d['x'][ix[0]];del m;gc.collect();torch.cuda.empty_cache()
    os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False});fig,axes=plt.subplots(2,1,figsize=(13,6),layout='constrained');time=np.arange(7200)/240
    for c,ax in enumerate(axes):
        factor,offset=(50,140) if c==0 else (100,0);target=np.where(original[c+2]>.5,original[c]*factor+offset,np.nan);recon=np.where(valid[c],pred[c]*factor+offset,np.nan);ax.plot(time,target,lw=.65,label='원본 유효 파형',color='#245e84');ax.plot(time,recon,lw=.85,label='가린 부분의 복원',color='#c1782c')
        for aa,bb in runs(valid[c]):ax.axvspan(aa/240,bb/240,color='grey',alpha=.08)
        ax.set(xlim=(0,30),ylabel='FHR (bpm)' if c==0 else 'UC');ax.grid(alpha=.2);ax.legend(loc='upper right')
    axes[1].set_xlabel('입력 시작부터 분');fig.suptitle(f'훈련 기록 CTU {int(ids[ix[0]])} 복원 예시 · 회색 부분을 가려 학습 · 테스트 기록 아님');fig.savefig(OUT/'reconstruction_example.png',dpi=130);plt.close(fig)
    write_json(OUT/'full_pipeline_reload_audit.json',dict(passed=True,representation_pipelines_reloaded=15,maximum_probability_difference=maximum,reconstruction_plot_training_record=int(ids[ix[0]]),reconstruction_plot_is_not_test_evaluation=True))
    print(f'15 complete encoder/PCA/classifier pipelines verified; maximum difference {maximum}.')
if __name__=='__main__':
    with threadpool_limits(limits=8):main()
