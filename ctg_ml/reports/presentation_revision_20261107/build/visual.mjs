import fs from 'node:fs/promises';
import path from 'node:path';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import {applyPresentationChartFont} from 'file:///C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1026.10807/skills/presentations/container_tools/artifact_tool_utils.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_research_revised_20261107.pptx'));
const base=(await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.kind','elements.text','elements.position']})).ndjson.trim().split('\n').map(JSON.parse);
const blue='#001CA0',fhr='#245E83',uc='#8260A9',green='#167C70',amber='#AB7000',red='#C54734',grey='#525F73';
const root=path.resolve('../../..');
function text(s,t,x,y,w,h,sz=38,c='#323232',bold=false,align='left'){
 const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:sz,color:c,bold,alignment:align,verticalAlignment:'middle'};a.text.insets=0;return a;
}
function rect(s,t,x,y,w,h,color=blue,sz=36){const a=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:color,line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:'Gmarket Sans Medium',fontSize:sz,color:'#FFFFFF',alignment:'center',verticalAlignment:'middle'};return a;}
function arrow(s,a,b){s.shapes.connect(a,b,{kind:'straight',fromSide:'right',toSide:'left',line:{fill:grey,width:3},tail:{type:'arrow'}});}
function clear(n,title){const s=p.slides.items[n-1];const es=base[n-1].elements;const titleEl=es.find(e=>e.kind==='textbox'&&e.position.top===46);for(const e of es){if(e.id===titleEl.id||e.text===`${String(n).padStart(2,'0')} / 22`||(e.kind==='image'&&e.position.height<30))continue;const col=e.kind==='image'?s.images:e.kind==='chart'?s.charts:e.kind==='table'?s.tables:s.shapes;col.deleteById(p.resolve(e.id).id);}p.resolve(titleEl.id).text=title;return s;}
function foot(s,t){text(s,t,110,960,1700,55,27,grey);}
function lead(s,t){text(s,t,110,180,1700,75,42,blue,true);}
function axis(title,min,max,major){return {title,textStyle:{fontSize:24,typeface:'Gmarket Sans Medium',fill:grey},titleTextStyle:{fontSize:26,typeface:'Gmarket Sans Medium'},min,max,majorUnit:major,majorGridlines:{fill:'#DFE4ED',width:1}};}
function scatter(s,x,y,w,h,series,{xmin=0,xmax=180,ymin=100,ymax=180,xt='시간 (초)',yt='FHR (bpm)'}={}){const c=s.charts.add('scatter',{position:{left:x,top:y,width:w,height:h},series:series.map(({color,...q})=>({...q,values:q.values.map(v=>v==null?null:Number(v.toFixed(4))),marker:{symbol:'none'},line:{fill:color??fhr,width:2.5}})),scatterOptions:{style:'line'},hasLegend:false,xAxis:axis(xt,xmin,xmax),yAxis:axis(yt,ymin,ymax),chartFill:'#FFFFFF'});applyPresentationChartFont(c,{fontFamily:'Gmarket Sans Medium'});return c;}
function bars(s,x,y,w,h,categories,series,max=100){const c=s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories,series,barOptions:{direction:'column',grouping:'clustered',gapWidth:100},hasLegend:series.length>1,legend:{position:'bottom',textStyle:{fontSize:25,typeface:'Gmarket Sans Medium'}},xAxis:{textStyle:{fontSize:28,typeface:'Gmarket Sans Medium'}},yAxis:axis('건수',0,max),dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:28,typeface:'Gmarket Sans Medium',fill:'#323232'}},chartFill:'#FFFFFF'});applyPresentationChartFont(c,{fontFamily:'Gmarket Sans Medium'});return c;}
async function raw(r){const z=await fs.readFile(path.join(root,`reports/ctu_all_traces_20261104/data/${r}.js`),'utf8');return JSON.parse(z.slice(z.indexOf('(')+1,z.lastIndexOf(')')));}
function segment(d,key,a,b,stride=4){const v=[],x=[];for(let i=Math.round(a*240);i<Math.round(b*240);i+=stride){x.push((i-a*240)/4);v.push(d[key][i]);}return {xValues:x,values:v};}
const t=Array.from({length:361},(_,i)=>i*.5);const f=t.map(v=>140+3*Math.sin(v*1.3)+Math.sin(v*2.7));
const pulse=t.map(v=>Math.abs(v-85)<35?60*(1+Math.cos(Math.PI*(v-85)/35))/2:0);
let s=clear(2,'CTG는 두 신호를 함께 보는 검사');
text(s,'FHR',110,280,360,75,70,fhr,true);text(s,'아기의 심박수\n1분에 몇 번 뛰는가?',110,385,470,160,39,fhr);
scatter(s,650,230,1150,320,[{name:'태아 심박수',xValues:t,values:f}],{ymin:100,ymax:180});
text(s,'UC',110,620,360,75,70,uc,true);text(s,'자궁수축 신호\n언제 수축하고 쉬는가?',110,725,500,150,39,uc);
scatter(s,650,590,1150,300,[{name:'자궁수축',xValues:t,values:pulse,color:uc}],{ymin:0,ymax:80,yt:'UC (상대값)'});
foot(s,'설명용 합성 파형. 위·아래 그래프의 같은 시간 지점을 함께 봅니다. UC가 오르면 FHR도 올라야 하는 것은 아닙니다.');
s.speakerNotes.text+='\n합성 신호는 측정 원리 설명용이며 실제 환자 데이터 아님.';
s=clear(3,'우리가 분석하는 CTU 데이터');
text(s,'552개 기록',110,235,680,100,72,blue,true);text(s,'원본 FHR·UC와 임상정보\n분만 중 병원에서 수집한 자료',110,365,750,170,43);
text(s,'현재 기준 모델은 468건',110,615,760,80,46,blue,true);text(s,'Step 2 구간의 전문가 판독을 예측\n출생 후 pH·Apgar는 별도 결과 정보',110,720,780,150,36);
bars(s,940,260,850,600,['정상','의심','병적'],[{name:'기록 수',values:[190,216,62],fill:blue,points:[{idx:0,fill:green},{idx:1,fill:amber},{idx:2,fill:red}]}],250);
foot(s,'숫자는 기록 수입니다. 원본 552건과 현재 기준 모델 468건을 구분합니다.');
s=clear(4,'AI가 맞히려는 정답은 무엇일까?');
const a=rect(s,'FHR·UC 파형',110,310,440,155,blue,42);const b=rect(s,'전문가 판독',735,310,440,155,blue,42);const c=rect(s,'정상 / 의심 / 병적',1360,310,450,155,blue,38);arrow(s,a,b);arrow(s,b,c);
text(s,'현재 연구',110,205,600,70,46,blue,true);text(s,'9명의 의견을 보존하고, 가장 많은 표를 받은 등급으로 평가',110,530,1700,95,43);
text(s,'별도 연구 질문',110,710,550,70,43,grey,true);text(s,'“출생 후 pH나 아기의 상태를 예측할 수 있을까?”',110,805,1700,80,42,grey);
foot(s,'전문가의 병적 판독과 실제 출생 후 산증·손상은 같은 정답이 아닙니다.');
s=clear(5,'Step은 판독한 시간 구간');
lead(s,'한 기록을 시간 순서대로 나누어 평가합니다');
const q1=rect(s,'Step 1\n1기 종료 전 60~30분',110,370,560,200,'#6677BB',40);const q2=rect(s,'Step 2\n1기 종료 전 마지막 30분',675,370,650,200,blue,40);const q3=rect(s,'Step 3\n분만 2기',1330,370,480,200,uc,40);
text(s,'시간의 흐름',110,280,500,60,34,grey);text(s,'분만 1기 종료',1130,600,420,70,37,blue,true);text(s,'출생',1650,600,200,70,37,uc,true);
text(s,'Step 2만 본 모델',110,745,650,65,44,blue,true);text(s,'마지막 30분 구간의 등급을 예측',790,745,1020,65,40);
foot(s,'Step은 질병의 단계가 아닙니다. Step 3은 5분 이상 있을 때 평가하며, 없는 구간을 정상으로 채우지 않습니다.');
s=clear(6,'기본 심박수와 작은 흔들림은 다릅니다');
lead(s,'같은 140 부근이어도 파형의 작은 오르내림을 함께 봅니다');
scatter(s,110,320,800,390,[{name:'변동 예시',xValues:t,values:f}],{ymin:120,ymax:160});
scatter(s,1010,320,800,390,[{name:'낮은 변동 예시',xValues:t,values:t.map(v=>140+.6*Math.sin(v*1.3))}],{ymin:120,ymax:160});
text(s,'작은 오르내림이 보임',110,740,800,80,43,green,true);text(s,'거의 평평하게 보임',1010,740,800,80,43,amber,true);
text(s,'기저선 = 기본 수준\n변동성 = 주변의 작은 흔들림',110,840,800,100,34);text(s,'얼마나 오래 지속되는지, 다른 소견과\n함께 나타나는지를 확인',1010,840,800,100,34);
foot(s,'설명용 합성 파형. 기저선 일반 정상 범위 110~160 bpm, 변동성 5~25 bpm. 짧은 그림만으로 등급 확정 불가');
s=clear(7,'여러 항목을 합쳐 최종 등급을 정합니다');
lead(s,'NICE 분만 중 기준을 이해하기 위한 판정 구조');
const labels=['기본 심박수','작은 변동','감속','자궁수축'];labels.forEach((z,i)=>text(s,z,410+i*285,290,270,65,34,blue,true,'center'));
const rows=[['정상',green,['괜찮음','괜찮음','괜찮음','괜찮음'],'주의·위험 없음'],['의심',amber,['괜찮음','주의','괜찮음','괜찮음'],'주의 1개'],['병적',red,['괜찮음','괜찮음','위험','괜찮음'],'위험 1개 이상']];
rows.forEach((r,j)=>{const y=390+j*165;text(s,r[0],110,y,260,80,52,r[1],true);r[2].forEach((z,i)=>rect(s,z,410+i*285,y,255,80,z==='위험'?red:z==='주의'?amber:green,32));text(s,r[3],1550,y,270,100,31,r[1],true);});
text(s,'주의 항목이 2개 이상이어도 병적으로 분류',410,890,1400,65,37,red,true);
foot(s,'색상만으로 이해하지 않도록 상태를 함께 표기했습니다. 과거 CTU의 FIGO 기반 라벨과 현재 NICE 기준은 구분합니다.');
// Slide 8 retains the matched-time synthetic curves.
s=clear(9,'신호가 없으면 “수축이 없다”로 해석하지 않습니다');
lead(s,'실제 UC 파형에서 보이는 차이');
const r1092=await raw(1092),r1188=await raw(1188);
scatter(s,110,330,800,400,[{name:'UC1092',...segment(r1092,'uc',45,50),color:uc}],{xmax:300,ymin:0,ymax:120,yt:'UC (장비 기록값)'});
scatter(s,1010,330,800,400,[{name:'UC1188',...segment(r1188,'uc',30,35),color:uc}],{xmax:300,ymin:0,ymax:120,yt:'UC (장비 기록값)'});
text(s,'CTU 1092: 올라갔다 내려오는 신호',110,770,800,100,37,uc,true);text(s,'CTU 1188: 일정값이 이어지는 신호',1010,770,800,100,37,red,true);
text(s,'품질을 확인한 뒤 수축 시점 평가',110,880,800,60,32);text(s,'결측·센서 상태 확인 후 분석',1010,880,800,60,32);
foot(s,'원본 5분 구간을 같은 축으로 표시. 129건은 5분 이상 동일값이 나타난 품질 의심 기록이며 고장 확정 건수가 아닙니다.');
s.speakerNotes.text+='\n원본 CTU1092 45~50분, CTU1188 30~35분. 원본4Hz에서 표시용1초 간격 추출, 보간 없음.';
s=clear(10,'모델이 처음 보는 기록으로 시험합니다');
lead(s,'5개 묶음 중 1개로 시험하고, 나머지로 학습합니다');
for(let j=0;j<5;j++){text(s,`${j+1}번째 시험`,110,330+j*100,300,75,32,blue);for(let i=0;i<5;i++)rect(s,i===j?'시험':'학습',440+i*270,330+j*100,240,75,i===j?red:'#6677BB',32);}
text(s,'기준 모델: 파형에서 추출한 36개 요약값으로 분류',110,865,1700,80,40,blue,true);
foot(s,'같은 기록의 모든 구간은 같은 묶음에 배정. 시험 기록은 사전학습·모델 선택에서도 제외합니다.');
// Case slides: replace general footer with concrete novice viewing cues.
const cues={11:'보는 곳: 120 부근의 기본 수준과 작은 흔들림. 큰 아래쪽 변화는 별도로 확인합니다.',12:'보는 곳: 심박수 수준은 안정적이지만 작은 변동과 지속시간도 함께 확인해야 합니다.',13:'보는 곳: 반복해서 깊게 내려가는 심박수와 회복. UC가 없는 부분은 관계 판독이 제한됩니다.',14:'보는 곳: 낮은 심박수 수준과 후반부 신호 변화. 실제 이상과 측정 오류를 구분해야 합니다.'};
for(let n=11;n<=14;n++){const e=base[n-1].elements.find(e=>e.kind==='textbox'&&e.position.top===985);p.resolve(e.id).text=cues[n];}
const callouts=[[11,'작은 흔들림을 확인',880,370,900,550,250,85],[12,'평평해 보이는 구간을 확대 확인',700,360,450,510,250,55],[13,'반복되는 큰 하강과 회복',780,350,1000,530,145,190],[14,'후반부 변화와 신호 품질 확인',770,350,1360,470,250,250]];
for(const [n,label,x,y,tx,ty,w,h] of callouts){const sl=p.slides.items[n-1];text(sl,label,x,y,770,65,32,blue,true);sl.shapes.add({geometry:'rect',position:{left:tx,top:ty,width:w,height:h},fill:'none',line:{fill:blue,width:2}});}
s=clear(16,'전문가 의견이 갈리면 정답도 달라질 수 있습니다');
lead(s,'CTU 1197의 실제 판독: 정상 4명, 의심 3명, 병적 2명');
bars(s,110,310,880,540,['정상','의심','병적'],[{name:'전문가 수',values:[4,3,2],fill:blue,points:[{idx:0,fill:green},{idx:1,fill:amber},{idx:2,fill:red}]}],5);
text(s,'3분류에서는',1100,345,650,65,40,blue,true);text(s,'가장 많은 표: 정상 4명',1100,445,650,100,42,green,true);
text(s,'정상 / 확인필요로 합치면',1100,635,650,65,36,blue,true);text(s,'정상 4명 vs 의심+병적 5명',1100,735,680,100,36,red,true);
foot(s,'과반수 합의와 최다득표를 구분합니다. 전문가별 의견을 보존하고 연구 목적에 맞게 집계해야 합니다.');
s=clear(17,'UC 결측 처리의 효과는 작았습니다');
lead(s,'병적을 놓친 수와 잘못 경고한 수를 함께 비교');
bars(s,110,310,1600,480,['병적 누락','병적 오탐'],[{name:'기존 모델',values:[33,17.9],fill:blue},{name:'UC 결측 처리',values:[32.7,17.1],fill:uc}],40);
text(s,'정확도 73.23%에서 73.46%로 소폭 상승',110,835,1700,75,40,blue,true);
foot(s,'468건, 10회 평균. 병적은 62건. 기존에 맞혔던 병적도 회당 1.0건 새로 놓쳐 안정적 개선으로 결론 내리지 않았습니다.');
s=clear(18,'오탐이 줄어도 병적을 더 놓칠 수 있습니다');
lead(s,'전체 구간 학습을 추가했을 때 나타난 변화');
bars(s,110,310,1600,480,['병적 누락','병적 오탐'],[{name:'Step 2만 학습',values:[72.3,64.7],fill:blue},{name:'전체 Step 학습',values:[81.3,37],fill:uc}],100);
text(s,'놓친 병적 증가',110,835,790,75,43,red,true);text(s,'잘못된 경고 감소',1010,835,790,75,43,green,true);
foot(s,'동일 1,268개 구간, 3회 평균. 두 모델 모두 36개 특징. 정확도는 72.61%에서 74.21%지만 누락 증가로 교체 보류');
s=clear(19,'정확도만 보면 놓칠 수 있는 문제');
lead(s,'예측 결과에서 두 가지 오류를 구분합니다');
const n1=rect(s,'실제 라벨: 병적',110,370,630,150,red,44);const n2=rect(s,'예측: 정상 또는 의심',1110,370,700,150,grey,42);arrow(s,n1,n2);
text(s,'누락: 병적을 발견하지 못함',110,545,1700,75,42,red,true);
const o1=rect(s,'실제 라벨: 정상 또는 의심',110,700,730,150,grey,39);const o2=rect(s,'예측: 병적',1210,700,600,150,red,44);arrow(s,o1,o2);
foot(s,'아래는 오탐: 불필요한 경고가 늘어나는 경우. 두 오류와 새로 발생한 누락을 함께 줄여야 합니다.');
s=clear(20,'임상정보는 언제 알 수 있는지가 중요합니다');
lead(s,'분만 중 예측에 쓸 정보와 출생 후 확인할 결과를 구분');
const pre=rect(s,'분만 중 알 수 있는 정보\n파형, 임신 주수, 일부 산모 정보',110,360,780,200,blue,40);const post=rect(s,'출생 후 확인하는 결과\npH, Apgar, 신생아 상태',1030,360,780,200,uc,40);
text(s,'모델 입력 후보',110,625,780,80,48,blue,true);text(s,'성능 검증·별도 예측 목표',1030,625,780,80,42,uc,true);
text(s,'항목별 결측과 사용 시점을 확인',110,770,780,100,36);text(s,'미래 결과를 입력하면\n실제보다 성능이 좋아 보일 수 있음',1030,770,780,110,36);
foot(s,'임상정보를 결합하면 좋아지는지는 후속 실험 과제입니다. 현재 개선을 입증한 결과는 아닙니다.');
s=clear(21,'다음 연구는 판독 근거부터 확인합니다');
lead(s,'의료진 검토와 모델 검증을 연결하는 순서');
const steps=[['1','파형 구간 표시','어디가 이상한가?'],['2','분석 기준 고정','어떤 입력·정답을 쓰는가?'],['3','같은 조건으로 비교','누락과 오탐이 줄었는가?'],['4','다른 병원에서 검증','새 데이터에서도 되는가?']];
steps.forEach((z,i)=>{text(s,z[0],110,320+i*145,150,90,62,blue,true);text(s,z[1],300,320+i*145,690,90,44,blue,true);text(s,z[2],1040,320+i*145,770,90,38);});
foot(s,'현재는 공개 분만 중 CTG의 내부 평가 단계입니다. 산전·가정용 환경에 그대로 적용할 성능은 아직 확인하지 않았습니다.');
s=clear(22,'발표에서 기억할 세 가지');
const ends=[['파형','FHR과 UC를 같은 시간축에서 함께 봅니다'],['정답','전문가 판독과 출생 후 결과를 구분합니다'],['평가','정확도와 함께 병적 누락·오탐을 확인합니다']];
ends.forEach((z,i)=>{text(s,z[0],110,310+i*210,350,100,61,blue,true);text(s,z[1],530,310+i*210,1280,120,45);});
foot(s,'근거: NICE NG229, FIGO, PhysioNet CTU-UHB, 별도 전문가 주석 및 로컬 반복 평가. 세부 출처는 발표자 노트에 수록');
// Explain the two errors before presenting their numeric comparisons.
// Keep the source sequence; each result chart labels both error types directly.
for(let i=0;i<p.slides.items.length;i++){
 const sl=p.slides.items[i];for(const sh of sl.shapes.items){const value=sh.text?.toString();if(value&&/^\d{2} \/ 22$/.test(value))sh.text=`${String(i+1).padStart(2,'0')} / 22`;}
}
await fs.mkdir('visual-after',{recursive:true});
for(let i=0;i<p.slides.items.length;i++){await fs.writeFile(`visual-after/slide-${i+1}.png`,new Uint8Array(await (await p.export({slide:p.slides.items[i],format:'png',scale:.75})).arrayBuffer()));}
await (await PresentationFile.exportPptx(p)).save('visual-candidate.pptx');
console.log('visual deck exported');




