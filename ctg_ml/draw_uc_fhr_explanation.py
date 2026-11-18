from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'Malgun Gothic', 'axes.unicode_minus':False, 'font.size':12})
out=Path(__file__).parent/'reports'/'uc_fhr_explanation_20261107'
out.mkdir(parents=True,exist_ok=True)
t=np.linspace(0,180,1801)
def pulse(center):
    d=(t-center)/40
    return np.where(abs(d)<=1,(1+np.cos(np.pi*np.clip(d,-1,1)))/2,0)
uc=pulse(70)
wiggle=2.4*np.sin(t*1.3)+1.2*np.sin(t*2.7)
fig=plt.figure(figsize=(17,8.2),facecolor='white')
gs=fig.add_gridspec(2,3,height_ratios=[2,1],left=.065,right=.98,top=.77,bottom=.20,wspace=.23,hspace=.17)
titles=['① 수축해도 심박수가 유지됨','② 수축과 함께 내려갔다 회복','③ 수축보다 늦게 내려갔다 회복']
subs=['감속이 없는 예시','조기 감속의 전형적인 모양','후기 감속의 전형적인 모양']
for i in range(3):
    a=fig.add_subplot(gs[0,i]); b=fig.add_subplot(gs[1,i],sharex=a)
    f=140+wiggle-(30*pulse(70 if i==1 else 105) if i else 0)
    for ax in [a,b]:
        ax.axvspan(30,110,color='#ede7fa',alpha=.7)
        ax.axvline(70,color='#806a9e',ls=':',lw=1.3)
        ax.axvline(110,color='#806a9e',ls='--',lw=1.3)
        ax.set_xlim(0,180); ax.grid(axis='y',color='#e4e8ed')
        ax.spines[['top','right']].set_visible(False)
    a.plot(t,f,color='#245e83',lw=1.5); a.axhline(140,color='#96a6b0',lw=.8,ls=':')
    a.set_ylim(95,165); a.set_yticks([100,120,140,160]); a.tick_params(labelbottom=False)
    a.set_title(titles[i]+'\n'+subs[i],fontsize=14,fontweight='bold',pad=22,loc='left')
    b.plot(t,uc,color='#8260a9',lw=2); b.set_ylim(-.05,1.3); b.set_yticks([0,1],['낮음','높음'])
    b.set_xticks([0,30,60,90,120,150,180]); b.set_xlabel('시간 (초) — 위·아래가 같은 시점')
    if i==0:
        a.set_ylabel('태아 심박수 FHR (bpm)'); b.set_ylabel('자궁수축 UC\n상대적 크기')
        a.text(15,151,'작은 변동을 유지',color='#245e83')
    else:
        center=70 if i==1 else 105
        end=110 if i==1 else 145
        a.annotate('심박수 최저점',xy=(center,110),xytext=(20,100),fontsize=11,arrowprops={'arrowstyle':'->','color':'#245e83'},color='#245e83')
        a.annotate('회복',xy=(end,140),xytext=(end+1,154),fontsize=11,arrowprops={'arrowstyle':'->','color':'#245e83'},color='#245e83')
    b.text(70,1.12,'수축 정점',ha='center',fontsize=10,color='#654480')
    b.text(113,.65,'수축 끝',fontsize=10,color='#654480')
fig.text(.065,.94,'UC와 FHR은 “같은 시간”에 맞춰 봅니다',fontsize=24,fontweight='bold')
fig.text(.065,.885,'보라색 배경 = 수축 중  |  점선 = 수축 정점  |  파선 = 수축 종료',fontsize=13,color='#555b64')
fig.text(.065,.115,'핵심: 얼마나 떨어졌는지뿐 아니라, 수축에 비해 언제 떨어지고 언제 회복하는지가 중요합니다.',fontsize=15,fontweight='bold')
fig.text(.065,.065,'설명용 합성 파형 · 실제 CTU 기록 아님 · 세 그림은 정상/의심/병적의 일대일 분류표가 아닙니다.',fontsize=11,color='#606773')
fig.text(.065,.032,'UC 높이는 실제 압력·강도를 뜻하지 않음. 판독에는 변동성, 감속 지속시간·반복성 및 임상 상황을 함께 평가합니다. 근거: NICE NG229.',fontsize=10,color='#606773')
fig.savefig(out/'uc_fhr_timing.png',dpi=160)
print(out/'uc_fhr_timing.png')
