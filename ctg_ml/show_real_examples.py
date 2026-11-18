"""Reproducible illustrative CTG examples, chosen without model scores."""
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ctg.features import runs
from ctg.data import load_config,load_dataset,annotation_votes,read_record,step2_bounds,preprocess,write_json

root=Path(__file__).resolve().parent
out=root/'reports/real_ctg_examples'
out.mkdir(parents=True,exist_ok=True)
c=load_config(root/'config.json');d,summary=load_dataset(c)
votes=annotation_votes(c['annotations_path'],c['repeat_policy'])
font_path='C:/Windows/Fonts/malgun.ttf'
def font(size):return ImageFont.truetype(font_path,size)
names=['정상','확인 필요 — 원래 라벨: 의심','확인 필요 — 원래 라벨: 병적']
colors=['#14796b','#b77708','#c0474b']
fig=Image.new('RGB',(1800,1400),'white');draw=ImageDraw.Draw(fig)
draw.text((80,25),'다운로드된 실제 CTU-UHB 파형과 전문가 라벨',font=font(34),fill='#162d40')
def panel(canvas,values,mask,left,top,width,height,lo,hi,ticks,title,color):
    pen=ImageDraw.Draw(canvas)
    pen.text((left,top-28),title,font=font(18),fill='#334155')
    for minute in range(31):
        px=left+minute*width/30
        pen.line((px,top,px,top+height),fill='#dce3e8' if minute%5==0 else '#eff2f5',width=1)
        if minute%5==0:pen.text((px-10,top+height+3),str(minute),font=font(16),fill='#475569')
    for tick in ticks:
        py=top+height-(tick-lo)/(hi-lo)*height
        pen.line((left,py,left+width,py),fill='#dce3e8')
        pen.text((left-48,py-10),str(tick),font=font(16),fill='#475569')
    for a,b in runs(mask & np.isfinite(values)):
        pts=[(left+i*width/7199,top+height-(float(values[i])-lo)/(hi-lo)*height) for i in range(a,b)]
        if len(pts)>1:pen.line(pts,fill=color,width=2)
        elif pts:pen.point(pts[0],fill=color)
records=[]
with zipfile.ZipFile(c['zip_path']) as archive:
    for label in range(3):
        candidates=[int(j) for j in d['train'] if d['y'][j]==label and d['x'][j,2].mean()>.95 and d['x'][j,3].mean()>.95]
        candidates.sort(key=lambda j:(-votes[int(d['record_ids'][j])].get(label+1,0),int(d['record_ids'][j])))
        j=candidates[0];rid=int(d['record_ids'][j]);v=votes[rid]
        raw,meta=read_record(archive,rid)
        a,b,source=step2_bounds(len(raw),meta['Pos. II.st.'])
        window=raw[a:b];x,q=preprocess(window)
        np.testing.assert_array_equal(x,d['x'][j])
        t=np.arange(7200)/240
        fhr=np.where(x[2]>.5,window[:,0],np.nan)
        uc=np.where(x[3]>.5,window[:,1],np.nan)
        title=f'{names[label]}  |  기록 {rid}  |  전문가 투표: 정상 {v.get(1,0)} · 의심 {v.get(2,0)} · 병적 {v.get(3,0)}'
        top=135+label*405
        draw.text((80,top-48),title,font=font(23),fill=colors[label])
        panel(fig,fhr,x[2]>.5,100,top+25,1600,175,0,250,[0,50,100,150,200,250],'태아 심박수 (bpm)',colors[label])
        panel(fig,uc,x[3]>.5,100,top+260,1600,85,0,200,[0,100,200],'자궁수축 (기록 단위)',colors[label])
        records.append({'record_id':rid,'original_class':label,'binary_class':int(label!=0),'expert_votes':dict(v),'source_split':'train','start_sample':a,'end_sample':b,'boundary_source':source,'quality':q})
        detail=Image.new('RGB',(7500,850),'white');dp=ImageDraw.Draw(detail)
        dp.text((100,20),title,font=font(30),fill=colors[label])
        panel(detail,fhr,x[2]>.5,150,100,7200,400,0,250,[0,50,100,150,200,250],'태아 심박수 (bpm)',colors[label])
        panel(detail,uc,x[3]>.5,150,590,7200,170,0,200,[0,100,200],'자궁수축 (기록 단위)',colors[label])
        detail.save(out/f'record_{rid}_fullwidth.png')
draw.text((600,1340),'가로축: 선택한 30분 구간 내 시간 (분)',font=font(22),fill='#334155')
draw.text((80,1380),'동일 축 범위 · 결측은 연결하지 않음 · 전문가 투표 라벨 · 전체 성능을 대표하는 표본 아님',font=font(16),fill='#475569')
fig.save(out/'comparison.png')
write_json(out/'provenance.json',{'selection':'Training records only; both channel valid fractions >95%; highest votes for original class, then lowest record ID. No model predictions used. Illustrative high-agreement examples, not a representative sample.','source_sha256':summary['source_sha256'],'dataset_sha256':summary['dataset_sha256'],'raw_matches_training_tensor':True,'records':records})
print(records,flush=True)
print(out/'comparison.png',flush=True)
