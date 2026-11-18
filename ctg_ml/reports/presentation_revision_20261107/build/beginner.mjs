import fs from 'node:fs/promises';
import path from 'node:path';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import {applyPresentationChartFont} from 'file:///C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1026.10807/skills/presentations/container_tools/artifact_tool_utils.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_step_binary_AUROC_20261108.pptx'));
const orig=[...p.slides.items],navy='#001CA0',grey='#525F73',green='#167C70',amber='#AB7000',red='#C54734';
function text(s,t,x,y,w,h,sz=36,c='#323232',bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:sz,color:c,bold,verticalAlignment:'middle'};a.text.insets=0;return a;}
function rect(s,t,x,y,w,h,fill=navy,size=38,color='#FFFFFF'){const a=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:'Gmarket Sans Medium',fontSize:size,color,alignment:'center',verticalAlignment:'middle'};return a;}
function clear(s,title){for(const x of [...s.shapes.items])s.shapes.deleteById(x.id);for(const x of [...s.tables.items])s.tables.deleteById(x.id);for(const x of [...s.charts.items])s.charts.deleteById(x.id);for(const x of [...s.images.items])if(x.position.height>30)s.images.deleteById(x.id);text(s,title,110,46,1700,100,56,navy,true);}
function table(s,rows,x,y,w,h,widths,size=30){const tb=s.tables.add({rows:rows.length,columns:rows[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values:rows});for(let r=0;r<rows.length;r++)for(let c=0;c<rows[r].length;c++){let a=tb.getCell(r,c);a.fill=r===0?navy:r%2?'#F0F3F9':'#FFFFFF';a.text.style={typeface:r===0?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:size,color:r===0?'#FFFFFF':'#323232',bold:r===0,verticalAlignment:'middle'};}return tb;}
function auc(s,y=245){rect(s,'',1340,y,470,440,'#EDF3FC');text(s,'AUROC란?',1370,y+25,410,60,38,navy,true);text(s,'두 집단을 얼마나 잘\n구별하는지 나타낸 값',1370,y+100,410,100,30);text(s,'0.5  무작위 수준\n1.0  완벽하게 구별',1370,y+225,410,90,31,navy,true);text(s,'정확도 %와는 다릅니다',1370,y+350,410,55,28,amber,true);}
function bars(s,x,y,w,h,categories,series){const c=s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories,series,barOptions:{direction:'column',grouping:'clustered',gapWidth:120},hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:25,typeface:'Gmarket Sans Medium'}},xAxis:{textStyle:{fontSize:29,typeface:'Gmarket Sans Medium'}},yAxis:{min:0,max:100,majorUnit:25,title:'정확도 (%)',textStyle:{fontSize:24,typeface:'Gmarket Sans Medium'},majorGridlines:{fill:'#DFE4ED',width:1}},dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:28,typeface:'Gmarket Sans Medium'}},chartFill:'#FFFFFF'});applyPresentationChartFont(c,{fontFamily:'Gmarket Sans Medium'});}
const agenda=orig[6].duplicate();clear(agenda,'오늘 볼 내용은 네 가지입니다');agenda.moveTo(1);
[['1','CTG 읽기','심박수와 자궁수축은 무엇을 보여줄까?'],['2','실제 파형 보기','전문가와 모델의 판단은 어디서 다를까?'],['3','우리 모델 평가','얼마나 맞히고, 어떤 오류가 남았을까?'],['4','다음 연구 방향','논문에서 무엇을 참고할 수 있을까?']].forEach((a,i)=>{const y=260+i*170;rect(agenda,a[0],110,y,110,100,navy,52);text(agenda,a[1],280,y,520,100,44,navy,true);text(agenda,a[2],870,y,940,100,38);});
text(agenda,'현재 검증은 Step별 판독입니다. 5분별 예측·알림은 향후 연구 계획으로 구분합니다.',110,960,1700,55,29,grey);
agenda.speakerNotes.text='초심자를 위한 발표 안내. 현재 수행 결과와 향후 연구 계획을 분리한다.';
let s=orig[2];clear(s,'원본 데이터와 평가 대상을 구분합니다');
rect(s,'원본 552개 기록',110,255,1700,125,navy,54);
rect(s,'기존 기준 실험',110,490,780,90,'#6677BB',40);rect(s,'전체 Step 확장 실험',1030,490,780,90,green,40);
text(s,'468개 기록',110,635,780,85,65,navy,true);text(s,'Step 2 구간만 평가',110,755,780,80,42);
text(s,'549개 기록',1030,635,780,85,65,green,true);text(s,'Step 1·2·3의 1,268개 구간',1030,755,780,80,40);
text(s,'한 기록에서 여러 Step이 나오므로, 1,268개 구간은 1,268명의 환자를 뜻하지 않습니다.',110,940,1700,80,30,grey);
orig[2].speakerNotes.text+='\n전체 Step 데이터: ctg_ml/runs/all_steps_20261107/dataset_summary.json. 원본552,평가549records/1268windows. 기존Step2cohort468.';
// Update the Step introduction so the old baseline is not mistaken for the current scope.
for(const sh of orig[4].shapes.items){const t=sh.text.toString();if(t==='Step 2만 본 모델')sh.text='현재 평가 범위';if(t==='마지막 30분 구간의 등급을 예측')sh.text='Step 1·2·3을 각각의 정답과 비교';}
// Teach error terms before the result charts.
orig[21].moveTo(p.slides.items.findIndex(x=>x.id===orig[17].id));
s=orig[19];clear(s,'전체 Step 학습 후, 어디가 좋아졌을까?');
text(s,'막대는 정확도, 아래 표는 놓친 병적과 잘못 경고한 구간 수입니다',110,170,1700,65,35,navy,true);
bars(s,110,240,1700,390,['Step 1','Step 2','Step 3'],[{name:'Step 2만 학습',values:[76.61,73.01,64.81],fill:'#8C9BB6'},{name:'전체 Step 학습',values:[77.71,74.79,67.02],fill:navy}]);
table(s,[['평가 구간','병적 누락: 기존 → 전체 학습','병적 오탐: 기존 → 전체 학습'],['Step 1 (513구간)','13.0 → 18.3  증가','25.0 → 13.3  감소'],['Step 2 (468구간)','33.0 → 37.7  증가','17.7 → 9.0  감소'],['Step 3 (287구간)','26.3 → 25.3  감소','22.0 → 14.7  감소']],110,665,1700,235,[400,650,650],29);
text(s,'정확도는 올랐지만 Step 1·2의 병적 누락은 늘었습니다. 두 오류를 함께 확인해야 합니다.',110,927,1700,55,31,amber,true);
text(s,'기존 저장 결과. 동일 36개 특징, 3회 반복 5분할 평균. 건수는 환자 수가 아닌 Step 구간 수입니다.',110,984,1700,30,23,grey);
s=orig[20];clear(s,'정상과 확인 필요를 나누어 보면?');
text(s,'확인 필요 = 의심 + 병적 · 기존 3분류 확률을 합친 이진 평가',110,175,1700,65,34,navy,true);
table(s,[['평가 구간','정확도','AUROC'],['Step 1','83.69%','0.922'],['Step 2','84.40%','0.917'],['Step 3','80.84%','0.867'],['전체','83.31%','0.911']],110,280,1160,420,[400,380,380],37);auc(s,255);
rect(s,'정상',110,770,280,80,green,38);rect(s,'의심 + 병적 = 확인 필요',450,770,820,80,'#AB7000',35);
text(s,'확인 필요 확률이 0.5 이상이면 확인 필요로 분류합니다.',110,880,1700,65,32,navy,true);
text(s,'이진 전용 재학습 아님. 1,268개 Step 구간, 3회 반복 평균. 논문과 정답·자료가 달라 AUROC의 직접 우열 비교는 불가.',110,960,1700,60,25,grey);
s.speakerNotes.text+='\n슬라이드 간소화를 위해 민감도/특이도 세부값은 여기 보존: Step1 82.79/84.51%,Step2 86.21/81.75%,Step3 90.63/61.05%,전체86.23/79.54%. 정상/의심+병적 수:269/244,190/278,95/192,전체554/714. 확인 필요라는 표현은 등급 통합의 설명용이며 임상 경보 확정 아님.';
// Add an actual first-page capture before explaining the paper.
const paper=orig[6].duplicate();clear(paper,'참고 논문: 국내 여러 병원의 CTG 연구');paper.moveTo(p.slides.items.findIndex(x=>x.id===orig[26].id)-1);
const b=await fs.readFile('../../paper_5min_review_20261108/paper_first_page.png');paper.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',position:{left:110,top:170,width:630,height:830},fit:'contain',alt:'첨부 논문의 첫 페이지 원본 캡처. 제목, 저자, 학술지와 초록 포함'});
text(paper,'Automated interpretation of\ncardiotocography using deep learning\nin a nationwide multicenter study',810,185,1000,190,38,navy,true);
text(paper,'공동 제1저자',810,420,1000,50,30,grey);text(paper,'Chang Eun Park · Byungjin Choi',810,480,1000,65,38,navy,true);
text(paper,'교신저자  Miran Kim · Hye Jin Chang',810,575,1000,65,32);
text(paper,'Scientific Reports · 2025\n15권, 논문번호 19617',810,685,1000,110,35);
text(paper,'핵심 질문: 짧은 CTG 구간의 이상을\nAI가 구별할 수 있을까?',810,825,1000,110,38,green,true);
text(paper,'DOI: 10.1038/s41598-025-02849-4',810,960,1000,45,26,grey);
paper.speakerNotes.text='원본 첨부 PDF 첫 페이지를 pypdfium2로 렌더링하여 비율 유지 삽입. 저자 전체 목록은 이미지에 보존. 공동제1저자Chang Eun Park,Byungjin Choi(footnote16);교신저자Miran Kim,Hye Jin Chang. Scientific Reports15:19617(2025). https://doi.org/10.1038/s41598-025-02849-4 . 이미지의 전체 본문을 발표 중 읽도록 요구하지 않고 우측 요약으로 안내.';
s=orig[26];clear(s,'논문에서는 이렇게 학습하고 평가했습니다');
text(s,'Park 등, Scientific Reports (2025) · 14개 병원 · 22,522건의 분만 기록',110,175,1700,65,31,navy,true);
const stages=[['① 5분씩 나누기','FHR·UC 파형'],['② 의료진 판독','정상 / 비정상'],['③ AI 학습','SE-ResNet50']];stages.forEach((v,i)=>{rect(s,v[0],110+i*405,290,370,85,navy,32);text(s,v[1],110+i*405,400,370,85,31);});
text(s,'두 전문의가 따로 판독하고, 의견이 다르면 선임 전문의가 결정',110,500,1160,55,28);
text(s,'비정상 항목: 후기·가변성 감속, 변이성 소실, 정현파 패턴',110,563,1160,55,26,grey);
text(s,'파형 + 7개 요약 특징을 함께 학습\nSE-ResNet50: 중요한 특징을 강조하는 딥러닝 모델',110,635,1160,100,28);
table(s,[['평가 데이터','내부 시험','외부 1','외부 2','외부 3'],['AUROC','0.880','0.862','0.895','0.862']],110,760,1160,155,[320,210,210,210,210],27);auc(s,280);
text(s,'현재 CTU는 Step별 3분류 정답입니다. 논문의 5분별 이진 정답과 같지 않습니다.',110,950,1700,65,29,amber,true);
// Make the ending actionable and distinguish results from the future goal.
s=orig[30];clear(s,'현재 결과와 다음 목표');
[['지금 확인한 것','Step별 전문가 판독을 예측하는 성능'],['아직 남은 문제','병적 누락과 오탐을 함께 줄이는 것'],['다음 연구 목표','5분별 의료진 판독을 확보한 뒤 시간별 평가']].forEach((v,i)=>{rect(s,v[0],110,265+i*205,500,100,i===2?green:navy,39);text(s,v[1],690,265+i*205,1120,115,41);});
text(s,'실시간 알림의 임상 성능은 아직 검증하지 않았습니다. 5분 단위 판독은 향후 연구 계획입니다.',110,930,1700,80,30,grey);
for(let i=0;i<p.slides.items.length;i++){const sl=p.slides.items[i];for(const sh of [...sl.shapes.items])if(/^\d{2} \/ \d{2}$/.test(sh.text.toString().trim()))sl.shapes.deleteById(sh.id);text(sl,`${String(i+1).padStart(2,'0')} / ${p.slides.items.length}`,1660,1020,160,40,24,grey);}
const requiredTables=[],requiredCharts=[];for(let i=0;i<p.slides.items.length;i++){if(p.slides.items[i].tables.items.length)requiredTables.push(i+1);if(p.slides.items[i].charts.items.length)requiredCharts.push(i+1);}
await fs.writeFile('beginner-owners.json',JSON.stringify({requiredTables,requiredCharts}));await fs.mkdir('beginner-after',{recursive:true});
for(let i=0;i<p.slides.items.length;i++)await fs.writeFile(`beginner-after/${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await(await p.export({slide:p.slides.items[i],format:'png',scale:.75})).arrayBuffer()));
await(await PresentationFile.exportPptx(p)).save('beginner-candidate.pptx');console.log(JSON.stringify({slides:p.slides.items.length,requiredTables,requiredCharts}));

