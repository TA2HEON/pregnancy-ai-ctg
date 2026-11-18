"""Render a local scientific report from completed, audited predictions."""
import argparse
import csv
import html
import json
import os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(ROOT/'artifacts/matplotlib-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(root):
    root=Path(root).resolve()
    results=json.loads((root/'results.json').read_text())
    audit=json.loads((root/'audit.json').read_text());assert audit['passed']
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    state=json.loads((root/'status.json').read_text(encoding='utf-8'))
    selections=[json.loads((root/f'fold_{k}/selection.json').read_text()) for k in range(1,6)]
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for k,ax in enumerate(axes.flat[:5],1):
        history=json.loads((root/f'fold_{k}/history.json').read_text())['history']
        ax.plot([r['epoch'] for r in history[1:]],[r['train_loss'] for r in history[1:]],label='학습 loss',color='#246cb4',alpha=.8)
        ax.plot([r['epoch'] for r in history],[r['log_loss'] for r in history],label='검증 log-loss',color='#158265',linewidth=2)
        selected=selections[k-1]['selected_epoch']
        ax.scatter([selected],[history[selected]['log_loss']],color='#e69026',s=65,zorder=5,label='선택 가중치')
        ax.set(title=f'Fold {k} · 선택 epoch {selected}',xlabel='Epoch',ylabel='Loss (낮을수록 좋음)',xlim=(-.5,30))
        ax.grid(alpha=.18)
    axes.flat[0].legend(fontsize=9)
    axes.flat[5].axis('off')
    steps=sum(s['optimizer_steps'] for s in selections)
    axes.flat[5].text(.02,.92,f'실제 역전파 + AdamW 학습\n\n최대 30 epoch / 조기 종료 patience 8\n학습률 0.00001 / 전체 가중치 미세조정\n총 optimizer step: {steps}\n\n학습: 분할당 280~281건\n검증: 94건 (종료 시점 선택)\n테스트: 93~94건 (학습에 미사용)\n\nEpoch 0 = 미세조정 전 가중치\n학습 loss는 매번 다른 내부 query에서 계산',va='top',linespacing=1.5)
    fig.suptitle('TabICLv2 CTG 미세조정 · 로컬 CPU 실제 학습 곡선',fontsize=18)
    fig.savefig(root/'learning_curves.png',dpi=150);plt.close(fig)
    before,after=results['pretrained'],results['finetuned']
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    labels=['정확도','확인필요 재현율','정상 오경보율 ↓'];fields=['accuracy','review_recall','normal_fpr'];xx=np.arange(3)
    for offset,r,label,color in [(-.18,before,'미세조정 전','#7b93ad'),(.18,after,'미세조정 후 선택 모델','#177e89')]:
        bars=axes[0].bar(xx+offset,[100*r[f] for f in fields],.35,label=label,color=color)
        axes[0].bar_label(bars,fmt='%.1f%%',fontsize=9,padding=3)
    axes[0].set(xticks=xx,xticklabels=labels,ylim=(0,105),ylabel='%',title='동일 468건 · 같은 26개 특징 · 고정 임계값 0.5')
    axes[0].legend(fontsize=9)
    cm=np.array(after['confusion_matrix']);axes[1].imshow(cm,cmap='Blues',vmin=0,vmax=278)
    for i in range(2):
        for j in range(2):axes[1].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=24,color='white' if cm[i,j]>150 else '#142d46')
    axes[1].set(xticks=[0,1],yticks=[0,1],xticklabels=['정상','확인필요'],yticklabels=['정상','확인필요'],xlabel='예측',ylabel='실제 라벨',title='미세조정 후 선택 모델 · 혼동행렬')
    fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
    rows={kind:list(csv.DictReader((root/(kind+'_oof_predictions.csv')).open(encoding='utf-8-sig'))) for kind in results}
    assert [r['record_id'] for r in rows['pretrained']]==[r['record_id'] for r in rows['finetuned']]
    c={kind:np.array([r['true_class']==r['predicted_class'] for r in rr]) for kind,rr in rows.items()}
    gained=int(np.sum(~c['pretrained']&c['finetuned']));lost=int(np.sum(c['pretrained']&~c['finetuned']))
    table=''.join(f'<tr><td>{label}</td><td>{100*r["accuracy"]:.2f}% ({r["correct"]}/468)</td><td>{100*r["review_recall"]:.2f}%</td><td>{100*r["normal_fpr"]:.2f}%</td><td>{r["roc_auc"]:.4f}</td><td>{r["log_loss"]:.4f}</td></tr>' for label,r in [('미세조정 전',before),('미세조정 후 선택 모델',after)])
    foldtable=''.join(f'<tr><td>{s["fold"]}</td><td>{s["completed_epochs"]}</td><td>{s["selected_epoch"]}</td><td>{s["baseline_validation_logloss"]:.5f} → {s["selected_validation_logloss"]:.5f}</td><td>{s["selected_weight_elements_changed"]:,}</td></tr>' for s in selections)
    delta=100*(after['accuracy']-before['accuracy'])
    duration=state['finished_at']-state['started_at']
    body=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>CTG TabICLv2 미세조정 결과</title>
    <style>body{{max-width:1100px;margin:36px auto;padding:0 20px;font:16px/1.7 'Malgun Gothic',sans-serif;color:#172c43;background:#f6f8fb}}section{{background:white;border-radius:14px;padding:24px;margin:22px 0}}h1{{font-size:29px}}h2{{font-size:21px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #dce5ed;text-align:left}}img{{width:100%;height:auto}}a{{color:#146c9b}}.lead{{font-size:20px;font-weight:bold}}</style>
    <h1>CTG TabICLv2 실제 미세조정 결과</h1>
    <p class="lead">정확도 {100*before['accuracy']:.2f}% → {100*after['accuracy']:.2f}% ({delta:+.2f}%p)</p>
    <p>같은 468건에서 정답으로 바뀐 기록 {gained}건, 오답으로 바뀐 기록 {lost}건입니다. 88% 목표에는 {'도달했습니다' if after['accuracy']>.88 else '도달하지 못했습니다'}. 이번 한 설정의 결과이며, 미세조정의 모든 가능성을 평가한 결과는 아닙니다.</p>
    <section><h2>동일 조건의 외부 5분할 비교</h2><table><tr><th>모델</th><th>정확도</th><th>확인필요 재현율</th><th>정상 오경보율</th><th>ROC-AUC</th><th>Log-loss</th></tr>{table}</table>
    <p>190건 정상 / 278건 확인필요(의심 216 + 병적 62). 모든 기록을 한 번씩 외부 테스트로 평가했습니다. ROC-AUC는 정확도가 아닙니다. 확인필요 라벨은 전문의 CTG 패턴 판독이며, 조산 여부 라벨이 아닙니다.</p><img src="comparison.png" alt="미세조정 전후 성능과 혼동행렬"></section>
    <section><h2>실제로 무엇을 학습했는가</h2><p>공식 FinetunedTabICLClassifier(tabicl 2.2.0)를 사용했습니다. 약 2,755만 개의 전체 파라미터를 역전파와 AdamW로 업데이트했습니다. 로컬 CPU 8개 연산 스레드에서 약 {duration/60:.1f}분이 걸렸으며, 원격 학습이나 CTG 업로드 없이 실행했습니다.</p>
    <p>기존 통계 특징 26개를 고정했습니다. 원본 CTG 파형의 결측 보간과 라벨 변경은 하지 않았습니다. TabICL 내부의 특징 전처리는 학습 기록에서 적합됩니다. 이는 원시 파형이나 그래프 이미지를 직접 학습하는 모델은 아닙니다.</p>
    <p>학습률 1e-5, weight decay 0.01, 최대 30 epoch, patience 8, 검증 log-loss 개선 기준 0.0001. 각 epoch는 학습 기록을 내부 context/query로 나누어 생성한 2개 변형의 meta-batch 1개를 사용합니다. 총 {steps}번 optimizer step을 수행했으며, warmup의 첫 step은 학습률 0입니다.</p>
    <table><tr><th>Fold</th><th>실행 epoch</th><th>선택 epoch</th><th>검증 log-loss 전 → 후</th><th>선택 가중치의 변경 원소 수</th></tr>{foldtable}</table>
    <p>공식 구현은 검증 성능이 나빠지면 epoch 0(미세조정 전)으로 복원할 수 있습니다. 따라서 위 결과는 검증으로 선택한 모델의 결과입니다. best.ckpt의 공식 epoch 필드는 최종 저장 시 최대 epoch로 기록되므로, 실제 선택 시점은 selection.json과 selected_weights.ckpt의 selected_epoch를 확인해야 합니다.</p>
    <img src="learning_curves.png" alt="5개 분할의 실제 학습 및 검증 곡선"></section>
    <section><h2>평가 데이터 분리와 재현 확인</h2><p>분할당 학습 280~281건만 가중치 업데이트에 사용했습니다. 검증 94건은 종료 시점 선택에만 사용했습니다. 이후 미세조정 전후 두 모델 모두 같은 개발 기록 374~375건을 ICL 예시로 저장했습니다. 외부 테스트 93~94건은 가중치 학습, 예시 저장, 종료 시점 선택에 사용하지 않았습니다. 5개 모델의 선택을 모두 고정한 후 테스트했습니다.</p>
    <p>저장 모델 {audit['reloaded_models']}개를 다시 불러와 테스트 예측을 재현했습니다. 최대 확률 차이 {audit['max_prediction_error']:.1g}. 저장된 context의 실제 특징과 라벨을 대조했습니다. 학습 기록의 그래디언트와 가중치 변화를 확인했고, 네트워크 연결 시도는 {audit['outbound_connection_attempts']}회였습니다. 미세조정 전 결과는 이전 26개 특징 평가와도 일치합니다.</p>
    <p>이 데이터는 여러 실험에서 반복해서 확인한 내부 코호트입니다. 이번 결과만으로 임상 성능이나 가정용 경보 성능을 확정할 수는 없습니다. 새로운 외부 데이터로 별도 검증이 필요합니다.</p>
    <p><a href="snapshot.html">학습 진행 화면 저장본</a> · <a href="protocol.json">고정 실험 설정</a> · <a href="results.json">수치 결과</a> · <a href="audit.json">재현 검증</a> · <a href="https://github.com/soda-inria/tabicl#fine-tuning">공식 미세조정 구현</a></p></section></html>'''
    (root/'REPORT.html').write_text(body,encoding='utf-8')
    print(json.dumps(dict(accuracy_change_percentage_points=delta,gained=gained,lost=lost,epochs=[s['completed_epochs'] for s in selections],selected_epochs=[s['selected_epoch'] for s in selections],seconds=duration),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);report(p.parse_args().run)
