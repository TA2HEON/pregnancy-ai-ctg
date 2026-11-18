import fs from 'node:fs/promises';
import {applyPresentationChartFont} from 'C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1017.11052/skills/presentations/container_tools/artifact_tool_utils.mjs';
const ROOT='C:/Users/user/Documents/ChatGPT/임산부 AI/';
const evidence=JSON.parse(await fs.readFile(ROOT+'presentations/CTG_20261019/build_visual/evidence.json','utf8'));
const BLUE='#001CA0',INK='#323232',FONT='Gmarket Sans Medium',BOLD='Gmarket Sans Bold',TEAL='#157E83',ORANGE='#BF7226';
function text(s,t,x,y,w,h,size=34,color=INK,bold=false,align='left'){
 const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=t;a.text.style={typeface:bold?BOLD:FONT,fontSize:size,color,alignment:align,verticalAlignment:'top',autoFit:'none',insets:0};return a;
}
function title(s,t,n){text(s,t,90,46,1740,105,64,BLUE,true,'center');text(s,`${n.toString().padStart(2,'0')} / 15`,1750,1017,100,35,22,'#6B7280',false,'right');}
function box(s,t,x,y,w,h,fill='#F1F4FC',color=BLUE,size=35){const a=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:BLUE,width:2}});a.text=t;a.text.style={typeface:FONT,fontSize:size,color,alignment:'center',verticalAlignment:'middle',insets:15,autoFit:'none'};return a;}
function connect(s,a,b,from='right',to='left',dashed=false){return s.shapes.connect(a,b,{kind:'straight',fromSide:from,toSide:to,line:{fill:BLUE,width:3,style:dashed?'dashed':'solid'},tail:{type:'triangle',width:'med',length:'med'}});}
function table(s,values,x,y,w,h,widths,size=29){
 const a=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});a.borders.assign({fill:'#D6DBE8',width:1});
 for(let i=0;i<values.length;i++)for(let j=0;j<values[0].length;j++){const c=a.getCell(i,j);c.fill=i===0?BLUE:i%2?'#F2F5FC':'#FFFFFF';c.text.style={typeface:i===0?BOLD:FONT,fontSize:size,color:i===0?'#FFFFFF':INK,verticalAlignment:'middle'};}
 return a;
}
function font(c){applyPresentationChartFont(c,{fontFamily:FONT});return c;}
function wave(s,r,channel,x,y,w,h){
 return font(s.charts.add('scatter',{position:{left:x,top:y,width:w,height:h},title:'',titlePlacement:'none',hasLegend:false,
  series:[{name:channel==='fhr'?'FHR (bpm)':'UC',xValues:r.time.map(v=>Number(v.toFixed(8))),values:r[channel],line:{fill:channel==='fhr'?BLUE:ORANGE,width:1.2},marker:{symbol:'none'},smooth:false}],
  scatterOptions:{style:'line'},displayBlanksAs:'gap',chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',
  xAxis:{min:0,max:30,majorUnit:5,numberFormatCode:'0',title:channel==='uc'?{text:'시간 (분)',textStyle:{fontSize:22}}:undefined,textStyle:{fontSize:22,fill:INK},majorGridlines:{fill:'#E5E9F2',width:1}},
  yAxis:{min:0,max:channel==='fhr'?250:200,majorUnit:50,title:{text:channel==='fhr'?'FHR (bpm)':'UC (원자료 단위)',textStyle:{fontSize:22}},textStyle:{fontSize:22,fill:INK},majorGridlines:{fill:'#E5E9F2',width:1}}}));
}
function bar(s,categories,values,x,y,w,h,colors=null,seriesName='정확도'){return font(s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},title:'',titlePlacement:'none',categories,series:[{name:seriesName,values:values.map(v=>Number(v.toFixed(6))),fill:BLUE,...(colors?{points:colors.map((fill,idx)=>({idx,fill}))}:{})}],hasLegend:false,barOptions:{direction:'column',gapWidth:80},chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',xAxis:{textStyle:{fontSize:25,fill:INK},majorGridlines:null},yAxis:{min:0,max:100,majorUnit:20,numberFormatCode:'0"%"',textStyle:{fontSize:24,fill:INK},majorGridlines:{fill:'#E5E9F2',width:1}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.0"%"',textStyle:{fontSize:29,fill:BLUE,bold:true}}}));}

export async function revise({presentation,input}){
 const ins=await presentation.inspect({kind:'image,table,chart',maxChars:200000});
 for(const n of input.slides){
  const s=presentation.slides.getItem(n-1);s.shapes.deleteAll();
  const kill=ins.records.filter(r=>r.slideIndex===n-1&&(r.kind!=='image'||r.position?.top>30)).map(r=>r.id);if(kill.length)presentation.delete(kill);
  if(n===2){
   title(s,'CTG를 실제 파형으로 이해하기',n);
   text(s,'CTG (Cardiotocography): 태아 심박수(FHR)와 자궁수축(UC)의 연속 기록',110,175,1700,70,34,BLUE,true);
   const a=evidence.records['1055'],b=evidence.records['1017'];
   text(s,'정상 예시  ID 1055',110,270,810,55,38,TEAL,true);text(s,'확인필요 예시  ID 1017',1010,270,810,55,38,ORANGE,true);
   text(s,'정상/의심/병적 투표 8/1/0',110,335,810,50,29);text(s,'투표 0/3/5, 원래 라벨은 병적',1010,335,810,50,29);
   wave(s,a,'fhr',80,405,850,255);wave(s,b,'fhr',980,405,850,255);
   wave(s,a,'uc',80,675,850,245);wave(s,b,'uc',980,675,850,245);
   text(s,'실제 모델 입력 30분, 원본 4 Hz. 같은 축으로 표시했으며 결측은 연결하지 않음',110,963,1700,52,28,'#6B7280');
   s.speakerNotes.text+='\n\n추가 그림: 실제 데이터 dataset.npz의 기록 1055와 1017. 유효 신호 95% 이상, 이진 라벨 지지 80% 이상, UC 범위 10 초과인 정상/병적 집단에서 각각 가장 작은 ID를 선택했습니다. 육안으로 차이가 크게 보이는 사례를 골라 모델 성능을 과장하지 않았습니다. 그래프는 모든 4Hz 표본의 역정규화 값이며 무효 위치는 null로 남깁니다. FHR의 기저 수준·변이·감속과 UC의 시간 관계를 읽는 구조를 설명하는 사례이며 단일 순간의 튀는 값만으로 정상 여부를 정하지 않습니다. 기준 라벨은 전문의 집계이고 모델 예측은 이 슬라이드에 표시하지 않았습니다.';
  }
  if(n===3){
   title(s,'현재 연구와 최종 시스템의 연결',n);
   text(s,'현재 완료한 연구',110,205,1700,60,41,BLUE,true);
   const a=box(s,'공개 CTG\nFHR + UC',110,320,420,160),b=box(s,'PC 학습·평가\n정상 / 확인필요',750,320,420,160),c=box(s,'성능·오답 분석\n내부 정확도 80.77%',1390,320,420,160);connect(s,a,b);connect(s,b,c);
   text(s,'향후 개발과 검증',110,595,1700,60,41,BLUE,true);
   const d=box(s,'가정용 센서\n신호 대응 검증',110,710,420,160,'#FFFFFF'),e=box(s,'휴대폰 추론\n온디바이스 실행',750,710,420,160,'#FFFFFF'),f=box(s,'상태·품질 표시\n검증한 알림 정책',1390,710,420,160,'#FFFFFF');connect(s,d,e);connect(s,e,f);
   text(s,'개념도: 센서 신호와 공개 CTG의 차이, 모바일 성능, 실제 알림 성능은 후속 검증 대상',110,960,1700,65,28,'#6B7280');
  }
  if(n===5){
   title(s,'552건에서 분석 대상 468건까지',n);
   const a=box(s,'원본 CTG\n552건',110,235,400,170),b=box(s,'기준 적용 후\n468건',760,235,400,170),c=box(s,'이진분류 평가\n정상 / 확인필요',1410,235,400,170);connect(s,a,b);connect(s,b,c);
   text(s,'제외 84건',110,490,700,65,39,BLUE,true);
   text(s,'최다 득표 동률 52건\n유효 전문의 5명 미만 1건\nFHR 유효 비율 50% 미만 31건',110,585,680,230,34);
   bar(s,['정상 (190건)','의심 (216건)','병적 (62건)'],[190/468*100,216/468*100,62/468*100],900,455,900,395,[TEAL,'#DDA75D','#B86C58'],'구성 비율');
   text(s,'분석 대상의 원래 라벨 구성',950,430,820,50,31,BLUE,true);
   text(s,'정상 190건 / 확인필요 278건 (의심 216 + 병적 62)',110,960,1700,65,34,BLUE,true);
   s.speakerNotes.text+='\n그림의 세 막대는 468건 안에서 원래 라벨별 구성 비율(정상40.6%, 의심46.2%, 병적13.2%)입니다. 정확도 그래프가 아닙니다. 각 원래 라벨 아래 건수를 함께 표시했습니다.';
  }
  if(n===6){
   title(s,'원시 파형과 통계 특징의 차이',n);
   text(s,'결측이 많은 실제 입력  ID 1318',110,190,1000,60,39,BLUE,true);
   wave(s,evidence.records['1318'],'fhr',85,295,990,380);
   text(s,'끊긴 구간은 보간하지 않고 마스크로 전달',110,710,950,65,34);
   text(s,'FHR 유효 52.3% / 가장 긴 연속 결측 487초',110,800,950,65,31,ORANGE,true);
   const a=box(s,'30분 × 4 Hz\n채널당 7,200개 표본',1200,225,600,135);
   const b=box(s,'파형 입력\nFHR·UC + 유효 마스크',1200,445,600,135);connect(s,a,b,'bottom','top');
   const c=box(s,'특징 입력\n분포·변동·추세·품질 등',1200,675,600,135);connect(s,b,c,'bottom','top');
   text(s,'CNN은 파형 표현을 학습하고, XGBoost·TabICLv2는 추출한 숫자 특징을 사용',110,950,1700,75,32,BLUE,true);
   s.speakerNotes.text+='\n추가 그림의 기록1318은 오답 중 FHR 유효 비율이 가장 낮은 사례입니다. 정상/의심/병적 투표5/2/0, 판독불가2명입니다. 그림은 FHR의 모든 4Hz 표본이며 결측을 null로 남겼습니다. 오른쪽 화살표는 데이터 표현의 변환을 설명하며, CNN의 예측 출력을 XGBoost에 입력하는 단일 연쇄 모델을 뜻하지 않습니다. 26개 특징은 34개 중 이벤트 proxy 8개 제외입니다.';
  }
  if(n===7){
   title(s,'같은 기록을 섞지 않는 5분할 평가',n);
   text(s,'각 기록은 테스트에서 한 번만 평가합니다.',110,180,1700,70,40,BLUE,true);
   const startX=340,startY=330,cw=230,ch=86,gap=20;
   for(let j=0;j<5;j++)text(s,`기록 묶음 ${j+1}`,startX+j*(cw+gap),260,cw,48,28,INK,false,'center');
   for(let i=0;i<5;i++){text(s,`평가 ${i+1}`,110,startY+i*110,190,65,32,BLUE,true);for(let j=0;j<5;j++)box(s,i===j?'테스트':'개발',startX+j*(cw+gap),startY+i*110,cw,ch,i===j?BLUE:'#E9EEF9',i===j?'#FFFFFF':INK,32);}
   text(s,'개발 집합 안에서 학습 280~281건과 검증 94건을 분리',110,900,1700,60,35,BLUE,true);
   text(s,'분할 구조 개념도. 테스트는 분할당 93~94건이며, 별도 병원 데이터로 검증한 결과는 아님',110,975,1700,60,28,'#6B7280');
   s.speakerNotes.text+='\n5×5 그림은 실제 테스트를 나누는 원칙을 나타낸 개념도입니다. 열의 가로폭은 정확한 기록 수에 비례하지 않습니다. 기록 묶음은 외부 테스트 분할이며 개발 영역 전체를 가중치 학습에 쓰는 것으로 오해하지 않도록 본문에 학습·검증 분리를 명시했습니다. TabICL 최종 ICL context는 선택 후 개발374/375건입니다.';
  }
  if(n===8){
   title(s,'입력 정보에 따른 모델 구조',n);
   const a=box(s,'CTG 원시 신호\nFHR + UC + 마스크',110,450,360,170);
   const b=box(s,'파형 표현 학습\n1D-CNN / ResNet',710,245,510,150),c=box(s,'통계 특징 추출\n18 / 26 / 34개 등',710,665,510,150);
   const d=box(s,'확인필요 점수\n파형 기반 모델',1430,245,390,150),e=box(s,'XGBoost / TabICLv2\n표 기반 모델',1410,665,410,150);
   connect(s,a,b);connect(s,a,c);connect(s,b,d);connect(s,c,e);
   text(s,'하이브리드: 파형 표현과 통계 특징을 함께 학습',110,875,1700,60,37,BLUE,true);
   text(s,'앙상블: 서로 다른 모델의 예측 점수를 결합',110,950,1700,60,35);
   s.speakerNotes.text+='\n모델 구조 개념도이며 각 신경망의 실제 층 수나 은닉 차원을 나타내지는 않습니다. 두 입력 경로와 hybrid/ensemble의 차이를 설명합니다. TabICLv2 미세조정은 표 기반 모델 경로의 가중치를 CTG 특징에 맞춰 업데이트하는 실험입니다.';
  }
  if(n===9){
   title(s,'모델별 정확도 비교',n);
   bar(s,['1D-CNN','XGBoost','파형·특징 결합','기존 앙상블','TabICLv2','TabICLv2 미세조정'],[75,79.06,80.13,80.77,80.56,80.77],90,255,1270,620,['#A3B2D5','#6A87C8','#4771B9','#2456AC','#157E83',BLUE]);
   table(s,[['모델','ROC-AUC'],['1D-CNN','0.8151'],['XGBoost','0.8508'],['파형·특징 결합','0.8692'],['기존 앙상블','0.8776'],['TabICLv2','0.8925'],['미세조정 후','0.8927']],1410,300,400,490,[250,150],27);
   text(s,'동일 468건의 고정 5분할 예측. 입력·내부 튜닝 방식은 모델별로 다름',110,915,1700,65,32,BLUE,true);
   text(s,'18개 특징 TabICLv2의 81.41%는 사후 관측 참고값으로, 주 평가를 대체하지 않음',110,985,1700,45,26,'#6B7280');
  }
  if(n===10){
   title(s,'실제 학습 곡선과 미세조정 결과',n);
   const h=evidence.history.history;
   font(s.charts.add('line',{position:{left:85,top:310,width:1040,height:525},title:'',titlePlacement:'none',categories:h.map(r=>String(r.epoch)),series:[{name:'학습 loss',values:h.map(r=>r.train_loss==null?null:Number(r.train_loss.toFixed(8))),smooth:false,line:{fill:BLUE,width:3},marker:{symbol:'none'}},{name:'검증 log-loss',values:h.map(r=>Number(r.log_loss.toFixed(8))),smooth:false,line:{fill:TEAL,width:4},marker:{symbol:'none'}}],displayBlanksAs:'gap',hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:26}},xAxis:{title:{text:'Epoch',textStyle:{fontSize:26}},textStyle:{fontSize:24}},yAxis:{min:.35,max:.5,majorUnit:.05,numberFormatCode:'0.00',title:{text:'Loss (낮을수록 좋음)',textStyle:{fontSize:25}},textStyle:{fontSize:24},majorGridlines:{fill:'#E5E9F2',width:1}}}));
   text(s,'Fold 1: 16 epoch 실행, 검증 기준 8 epoch 선택',110,215,1700,70,36,BLUE,true);
   table(s,[['지표','전','후'],['정확도','80.56%','80.77%'],['확인필요 재현율','83.81%','83.81%'],['정상 오경보율','24.21%','23.68%'],['정답 수','377','378']],1190,350,620,390,[310,155,155],28);
   text(s,'실제 가중치 업데이트 수행\n개선은 정답 1건 증가 수준',1200,800,610,120,32,BLUE,true);
   text(s,'전체 5분할 실행 epoch 16/11/8/13/11, 선택 epoch 8/3/0/5/3. Epoch 0은 원래 가중치',110,975,1700,60,27,'#6B7280');
   s.speakerNotes.text+='\n곡선은 fold_1/history.json의 실제 기록입니다. 첫 epoch의 warmup learning rate는 0입니다. 매 epoch 학습 내부 context/query를 새로 나누므로 학습 loss가 흔들리며 고정 검증 집합의 log-loss와 평가 표본이 다릅니다. 곡선 한 개를 다섯 분할 전체의 대표 성능으로 해석하지 않습니다. 최종 성능 표는 468건 pooled OOF입니다.';
  }
  if(n===11){
   title(s,'전문의 의견 일치도와 오류의 관계',n);
   bar(s,['지지율 2/3 미만','2/3 이상~80% 미만','80% 이상'],[45/79*100,132/174*100,201/215*100],100,260,1140,610,['#B86C58','#DDA75D',TEAL]);
   table(s,[['지지율','오답 / 전체'],['2/3 미만','34 / 79'],['2/3~80%','42 / 174'],['80% 이상','14 / 215']],1300,330,510,330,[270,240],29);
   text(s,'90건의 오답 중\n76건은 지지율\n80% 미만 집단',1300,735,510,180,38,BLUE,true);
   text(s,'93.5%는 일부 기록의 사후 분석입니다. 전체 정확도는 80.77%로 동일합니다.',110,970,1700,65,29,'#6B7280');
  }
  if(n===14){
   title(s,'모바일에서 동작할 처리 흐름',n);
   text(s,'향후 구현 개념도: 학습은 PC, 실제 추론은 휴대폰에서 수행',110,185,1700,75,38,BLUE,true);
   const labels=['신호 입력\n저장 CTG / 센서','품질 확인\n결측·연결 상태','입력창 구성\n30분 창 갱신','온디바이스 추론\n경량 모델 후보','상태 표시\n확인필요 알림'];
   const nodes=labels.map((t,i)=>box(s,t,90+i*355,360,300,180));for(let i=0;i<4;i++)connect(s,nodes[i],nodes[i+1]);
   table(s,[['PC에서 준비','휴대폰에서 검증'],['학습 모델과 고정 전처리 저장','변환 전후 예측이 일치하는지'],['ONNX 등 변환 가능성 확인','지연시간·메모리·발열·배터리'],['임계값·연속 알림 정책 설계','시간당 오경보·검출 지연·미검출']],110,650,1700,285,[850,850],30);
   text(s,'현재 모바일 구현·센서 연동·119 자동 연계의 완료 화면이 아니며, 모두 후속 검증 대상',110,975,1700,60,28,'#6B7280');
  }
  if(n===15){
   title(s,'11월 12일 모델 발표 준비 일정',n);
   text(s,'2026년 11월 12일 모델 발표 예정',110,190,1700,80,47,BLUE,true);
   const dates=['10/19 완료','10/20–10/26','10/27–11/02','11/03–11/11','11/12 예정'];
   const desc=['모델 비교\n오답 분석','라벨·구간 검토\n13건 + 14건','개선 실험\n모바일 후보','재생 데모\n발표 정리','모델 발표\n피드백 반영'];
   const nodes=[];for(let i=0;i<5;i++){text(s,dates[i],90+i*355,325,300,65,33,BLUE,true,'center');nodes.push(box(s,desc[i],90+i*355,440,300,185,i===0?BLUE:'#F1F4FC',i===0?'#FFFFFF':INK,32));if(i)connect(s,nodes[i-1],nodes[i]);}
   text(s,'10/20–11/11은 준비 일정 제안이며, 센서·실기기 준비 상황에 따라 조정',110,705,1700,80,32);
   text(s,'지도교수님 논의 요청',110,840,1700,60,40,BLUE,true);
   text(s,'라벨 집계 원칙 / 결측 처리 기준 / 병원 데이터 범위 / 모바일 알림 평가 목표',110,925,1700,85,33);
  }
 }
 await presentation.render({slide:input.slides.map(n=>n-1)});
 return {slides:input.slides,count:presentation.slides.items.length};
}
