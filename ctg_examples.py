from pathlib import Path
import sys
import os
os.environ['MPLCONFIGDIR']=str(Path(__file__).parent/'ctg_examples'/'mplconfig')
sys.path.insert(0,str(Path(__file__).parent/'ctg_examples'/'dependencies'))
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

OUT=Path(__file__).parent/'ctg_examples'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11})
ZIP=Path('C:/Users/user/Downloads/ctu-chb-intrapartum-cardiotocography-database-1.0.0.zip')
def read(record):
    with zipfile.ZipFile(ZIP) as z:
        name=next(n for n in z.namelist() if n.endswith('/'+record+'.hea'))
        lines=z.read(name).decode().splitlines()
        fs=float(lines[0].split()[2])
        a=np.frombuffer(z.read(name[:-4]+'.dat'),dtype='<i2').reshape(-1,2).astype(float)/100
        a[a[:,0]==0,0]=np.nan
        return np.arange(len(a))/fs/60,a

if __name__=='__main__':
    fig,axs=plt.subplots(4,1,figsize=(16,12),layout='constrained')
    for ax,r in zip(axs,['1001','1340','2011','2039']):
        t,a=read(r)
        ax.plot(t,a[:,0],lw=.6)
        ax.axhspan(110,160,color='green',alpha=.06)
        ax.set(title=r,ylim=(50,210),ylabel='FHR (bpm)',xlabel='기록 시작 후 시간 (분)')
        ax.grid(alpha=.3)
    fig.savefig(OUT/'overview.png',dpi=110)
    plt.close(fig)
    cases=[('2039',5,25,'A. 비교적 안정적으로 보이는 구간','stable.png'),
           ('1340',30,50,'B. 반복되는 심박 저하를 확인해야 하는 구간','drops.png')]
    for record,start,end,title,filename in cases:
        t,a=read(record)
        mask=(t>=start)&(t<=end)
        t,a=t[mask],a[mask]
        fig,axs=plt.subplots(2,1,figsize=(13,5.8),sharex=True,gridspec_kw={'height_ratios':[3,1]})
        fig.subplots_adjust(top=.80,bottom=.18,left=.08,right=.98,hspace=.12)
        fig.text(.08,.95,title,fontsize=19,weight='bold')
        fig.text(.08,.885,f'CTU-UHB 기록 {record} · 기록 시작 후 {start}–{end}분 · 원본 4 Hz / 평활화 없음',fontsize=11,color='#475569')
        ax=axs[0]
        ax.axhspan(110,160,color='#dcebe2',alpha=.75)
        ax.plot(t,a[:,0],color='#155e75',lw=.85)
        ax.set(ylim=(50,200),ylabel='태아심박수 (bpm)')
        ax.set_yticks([60,80,100,110,130,150,160,180,200])
        ax.grid(alpha=.2)
        ax.text(.995,1.03,'연녹색: 기저 심박수 참고 범위 110–160 bpm (자동 정상 판정 영역 아님)',transform=ax.transAxes,ha='right',fontsize=9,color='#475569')
        if record=='1340':
            for lo,hi in [(34,36),(40,42),(42,44)]:
                idx=np.where((t>=lo)&(t<=hi)&np.isfinite(a[:,0]))[0]
                j=idx[np.argmin(a[idx,0])]
                ax.annotate('심박 저하',xy=(t[j],a[j,0]),xytext=(t[j]+.6,185),color='#b45309',fontsize=10,arrowprops={'arrowstyle':'->','color':'#b45309','lw':1.2})
        else:
            ax.annotate('작은 오르내림이 이어짐',xy=(22,128),xytext=(21,182),fontsize=11,color='#155e75',arrowprops={'arrowstyle':'->','color':'#155e75'})
        axs[1].plot(t,a[:,1],color='#7c3aed',lw=.8)
        axs[1].set(ylabel='자궁수축\n(장비 단위)',xlabel='기록 시작 후 시간 (분)',xlim=(start,end),ylim=(0,150))
        axs[1].xaxis.set_major_locator(MultipleLocator(2))
        axs[1].grid(alpha=.2)
        fig.text(.08,.065,'출생 후 pH 7.32 · 그림은 선택 구간의 교육용 관찰이며 전문의 확정 판독이 아닙니다.',fontsize=10,color='#475569')
        fig.text(.08,.025,'FHR의 0 값은 빈 구간으로 표시했습니다. 그 외 잡음·혼입 가능 신호는 원본 그대로 남겨두었습니다.',fontsize=9,color='#64748b')
        fig.savefig(OUT/filename,dpi=140)
        plt.close(fig)
