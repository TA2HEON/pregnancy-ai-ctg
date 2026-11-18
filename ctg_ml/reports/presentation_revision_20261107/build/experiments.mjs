import fs from 'node:fs/promises';
import path from 'node:path';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_visual_guide_20261108.pptx'));
const root=path.resolve('../../..');
const navy='#001CA0',grey='#525F73',green='#167C70',amber='#AB7000';
function text(s,t,x,y,w,h,size=36,color='#323232',bold=false){let a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:size,color,bold,verticalAlignment:'middle'};a.text.insets=0;return a;}
function box(s,t,x,y,w,h,fill=navy,size=35){let a=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:'Gmarket Sans Medium',fontSize:size,color:'#FFFFFF',alignment:'center',verticalAlignment:'middle'};return a;}
function arrow(s,a,b){s.shapes.connect(a,b,{kind:'straight',fromSide:'right',toSide:'left',line:{fill:grey,width:3},tail:{type:'arrow'}});}
function page(title,index){const s=p.slides.items[6].duplicate();s.moveTo(index);for(const x of [...s.shapes.items])s.shapes.deleteById(x.id);for(const x of [...s.images.items])if(x.position.height>30)s.images.deleteById(x.id);for(const x of [...s.tables.items])s.tables.deleteById(x.id);text(s,title,110,46,1700,100,56,navy,true);text(s,`${String(index+1).padStart(2,'0')} / 27`,1660,1020,160,40,24,grey);return s;}
let s=page('기존 36개 특징 모델과 개선할 부분',20);
text(s,'파형의 정보를 요약한 뒤 정상·의심·병적을 예측',110,185,1700,70,41,navy,true);
const a=box(s,'30분 FHR·UC\n시간 순서가 있는 파형',110,330,450,150),b=box(s,'36개 요약 특징\nFHR 23개 + UC 13개',735,330,450,150),c=box(s,'TabICL\n3개 등급의 확률',1360,330,450,150);arrow(s,a,b);arrow(s,b,c);
text(s,'① 시간 변화',110,580,510,65,40,navy,true);text(s,'언제 감속했는지, 어떻게\n회복했는지 더 반영할 수 있을까?',110,670,510,140,33);
text(s,'② 신호의 품질',710,580,510,65,40,navy,true);text(s,'UC 결측이나 검출 오류가\n요약 특징에 영향을 줄까?',710,670,510,140,33);
text(s,'③ 판독 의견 차이',1310,580,510,65,40,navy,true);text(s,'최다득표 등급 외에\n전문가별 의견도 도움이 될까?',1310,670,510,140,33);
text(s,'위 항목은 개선 가설입니다. 기존 모델의 오답 원인이 모두 이 때문이라고 입증한 것은 아닙니다.',110,935,1700,70,28,grey);
s.speakerNotes.text='기존 모델: 36개 특징 TabICL. 자료: ctg_ml/runs/uc_missing_20261104/protocol.json 및 기존 평가 자료. 시간적 특징이 전혀 없다는 의미가 아니라 추가 시간 구조가 도움이 되는지 실험하는 가설이다. TabICL 문맥 학습과 신경망 가중치 학습을 구분한다.';
s=page('기존 방식 외에 진행한 네 가지 실험',21);
const cards=[['1. 데이터·검출 처리','UC 결측 마스크, 전체 Step 활용\n기저선·감속·회복 검출 개선','입력에서 잘못된 정보를 줄이는 접근'],['2. 시간 변화 학습','구간별 변화 특징 추가\n원본 파형 직접 학습(TCN·Transformer)','요약값 외에 시간 순서를 활용'],['3. 파형 사전학습','학습용 파형에서 패턴을 먼저 학습\n분류 학습 또는 36개 특징에 결합','테스트 파형은 사전학습에서도 제외'],['4. 전문가 의견 활용','전문가별 판독 예측 확률을 평균\n기존 모델 확률과 50:50 결합','테스트 시 실제 전문가 표를 입력하지 않음']];
cards.forEach((v,i)=>{const x=110+(i%2)*880,y=215+Math.floor(i/2)*355;box(s,v[0],x,y,820,75,navy,38);text(s,v[1],x+20,y+100,780,120,35);text(s,v[2],x+20,y+237,780,65,29,green,true);});
text(s,'TCN = Temporal Convolutional Network(시간 합성곱 신경망). 아래 비교는 저장된 실험 결과를 정리한 것입니다.',110,955,1700,55,26,grey);
s.speakerNotes.text='실행 결과 근거: ctg_ml/runs/uc_missing_20261104; all_steps_20261107; detector_morphology_20261027/final_nonoverlap; segment_sequence_20261027; raw_waveform_comparison_20261027; ctu_selfsupervised_20261027; ssl_representation_repeated_20261027; expert_opinions_20261027; expert_blend_repeated_20261028. 새 학습 실험을 이번 PPT 편집 중 수행한 것은 아니다.';
async function load(dir,file){const st=(await fs.readFile(path.join(root,'runs',dir,file),'utf8')).trim().split(/\r?\n/);const h=st.shift().split(',');return st.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[h[i],v])));}
const specs=[['파형 직접 학습(TCN)','raw_waveform_comparison_20261027','repeat_comparison.csv','tcn'],['사전학습 후 분류','ctu_selfsupervised_20261027','repeat_comparison.csv','ssl_finetune'],['사전학습 정보 결합¹','ctu_selfsupervised_20261027','repeat_comparison.csv','guarded_ssl_fusion'],['사전학습 특징 52개²','ssl_representation_repeated_20261027','repeat_comparison.csv','ssl_representation52'],['구간별 변화 57개','segment_sequence_20261027','comparison.csv','trajectory57'],['전문가 확률 50:50','expert_blend_repeated_20261028','repeat_comparison.csv','baseline50_expert50']];
const rows=[['방법','반복','정확도 (%)','병적 누락 ↓','병적 오탐 ↓','추가 누락 ↓']];const evidence=[];
for(const [label,dir,file,m] of specs){const data=await load(dir,file),a=data.filter(x=>x.method==='baseline36'),b=data.filter(x=>x.method===m);const mean=(arr,k)=>arr.reduce((v,x)=>v+(k==='path_fn'&&x.path_fn==null?62-Number(x.path_tp):Number(x[k])),0)/arr.length;const pair=(k,d=1,mul=1)=>`${(mean(a,k)*mul).toFixed(d)} → ${(mean(b,k)*mul).toFixed(d)}`;rows.push([label,`${b.length}회`,pair('accuracy',2,100),pair('path_fn'),pair('path_fp'),mean(b,'additional_misses').toFixed(1)]);evidence.push({label,file:`ctg_ml/runs/${dir}/${file}`,method:m,n:b.length,baseline:a,experiment:b});}
s=page('개선 실험의 결과 비교',22);
text(s,'각 행: 같은 분할의 기존 36개 모델 → 해당 실험 모델',110,175,1700,60,38,navy,true);
const tb=s.tables.add({rows:7,columns:6,left:110,top:275,width:1700,height:560,columnWidths:[460,110,320,285,285,240],values:rows});for(let r=0;r<7;r++)for(let c=0;c<6;c++){const ce=tb.getCell(r,c);ce.fill=r===0?navy:r%2?'#F0F3F9':'#FFFFFF';ce.text.style={typeface:r===0?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:r===0?29:28,color:r===0?'#FFFFFF':'#323232',bold:r===0,verticalAlignment:'middle'};}
text(s,'Step 2 468건(병적 62건), 반복 5분할 평균. 반복 수·분할이 달라 행 사이의 단순 순위 비교는 피합니다.\n추가 누락 = 기존 모델이 맞혔으나 새 모델이 놓친 병적. 평균 누락이 줄어도 추가 누락이 생길 수 있습니다.',110,855,1700,85,26,grey);
text(s,'¹ 조건부 확률 결합의 초기 3회 결과.  ² 새 7개 분할에서 별도로 평가한 특징 결합 방식으로, ¹과 같은 모델이 아닙니다.',110,950,1700,55,25,grey);
s.speakerNotes.text='출처와 계산: '+JSON.stringify(evidence)+'\naccuracy는 100배, path_fn이 없는 파일은 62-path_tp로 계산. 각 행의 기준 모델은 해당 파일의 baseline36 평균. 반복 관측은 독립 신규 환자가 아니며 통계적 유의성을 주장하지 않는다. 모든 소수 건수는 반복 평균.';
await fs.writeFile('experiments-evidence.json',JSON.stringify({rows,evidence},null,2));
s=page('실험에서 확인한 점과 다음 연구 방향',23);
box(s,'확인한 결과',110,210,480,85,navy,40);text(s,'단순히 모델을 복잡하게 해도 성능이 좋아지지는 않았습니다.\n구간별 변화는 오탐을 줄였지만 누락이 늘었고, 전문가 결합은 반대였습니다.',110,325,1700,130,36);
const stages=[['1. 오류 원인 확인','신호 품질·감속 검출을 검토\n반복 오답의 입력 특징 확인'],['2. 평가 기준 고정','학습·선택·평가 분할을 분리\n추가 누락과 오탐을 함께 비교'],['3. 독립 검증','고정한 모델을 새 자료에 적용\n의료진 판독과 일치도 확인']];
stages.forEach((v,i)=>{let x=110+i*580;box(s,v[0],x,540,540,85,i===0?green:navy,37);text(s,v[1],x,655,540,130,33);});
text(s,'현재 결론: 병적 추가 누락 없이 오탐을 안정적으로 줄인 대체 모델은 아직 확인하지 못했습니다.',110,845,1700,90,33,amber,true);
text(s,'다음 단계는 연구 계획입니다. 동일 CTU 자료의 반복 개선 결과를 독립적인 임상 검증으로 해석하지 않습니다.',110,955,1700,55,26,grey);
s.speakerNotes.text='앞선 표 및 기존 UC 결측·전체 Step 평가 결과를 종합한 연구 방향. 복잡성 자체의 효과를 통계적으로 검정한 것은 아니며 현재 실험 구성에서 단순 성능 개선이 없었다는 해석. 외부 검증과 판독 주석 수집은 후속 계획으로 미수행.';
for(let i=0;i<p.slides.items.length;i++)for(const sh of p.slides.items[i].shapes.items)if(/^\d{2} \/ (23|27)$/.test(sh.text.toString().trim()))sh.text=`${String(i+1).padStart(2,'0')} / 27`;
await fs.mkdir('experiments-preview',{recursive:true});for(let i=20;i<24;i++)await fs.writeFile(`experiments-preview/slide-${i+1}.png`,new Uint8Array(await(await p.export({slide:p.slides.items[i],format:'png',scale:.75})).arrayBuffer()));
await(await PresentationFile.exportPptx(p)).save('experiments-candidate.pptx');console.log('saved',p.slides.items.length);
