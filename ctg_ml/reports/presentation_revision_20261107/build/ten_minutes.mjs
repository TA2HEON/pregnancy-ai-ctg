import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_beginner_visual_20261108.pptx'));
const source=[...p.slides.items],order=[1,3,28,29,6,12,15,21,23,30,25,33],keep=order.map(i=>source[i-1]);
for(const s of [...p.slides.items])if(!keep.some(k=>k.id===s.id))s.delete();for(let i=0;i<keep.length;i++)keep[i].moveTo(i);
const navy='#001CA0',grey='#525F73',green='#167C70',amber='#AB7000';
function text(s,t,x,y,w,h,sz=36,c='#323232',bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:sz,color:c,bold,verticalAlignment:'middle'};a.text.insets=0;return a;}
function box(s,t,x,y,w,h,c=navy,sz=38){const a=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:c,line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:'Gmarket Sans Medium',fontSize:sz,color:'#FFFFFF',alignment:'center',verticalAlignment:'middle'};return a;}
function clear(s,title){for(const x of [...s.shapes.items])s.shapes.deleteById(x.id);for(const x of [...s.tables.items])s.tables.deleteById(x.id);for(const x of [...s.charts.items])s.charts.deleteById(x.id);for(const x of [...s.images.items])if(x.position.height>30)s.images.deleteById(x.id);text(s,title,110,46,1700,100,56,navy,true);}
for(const sh of keep[4].shapes.items){if(sh.text.toString()==='현재 평가 범위')sh.text='549개 기록';if(sh.text.toString()==='Step 1·2·3을 각각의 정답과 비교')sh.text='1,268개 Step 구간의 3분류 평가';}
for(const sh of keep[5].shapes.items){if(sh.text.toString().startsWith('실제 가정용'))continue;if(sh.text.toString().includes('36개 요약값')){sh.text='Step별 파형을 36개 요약값으로 바꾸어 TabICL 모델로 분류';sh.text.style={typeface:'Gmarket Sans Bold',fontSize:35,color:navy};}}
for(const sh of keep[7].shapes.items)if(sh.text.toString()==='전체 구간 학습을 추가했을 때 나타난 변화')sh.text='3분류 정확도 72.61% → 74.21% · 누락과 오탐은 다르게 변함';
let s=keep[9];clear(s,'우리 결과와 논문 수치를 어떻게 읽을까?');
box(s,'논문 · 내부 시험',110,215,800,85,navy,40);box(s,'우리 모델 · 내부 반복 평가',1010,215,800,85,green,38);
text(s,'AUROC 0.880',110,335,800,105,65,navy,true);text(s,'AUROC 0.911',1010,335,800,105,65,green,true);
const rows=[['비교 조건','논문','우리 CTU 연구'],['판독 단위','의료진이 직접 판독한 5분','Step별 판독'],['구분할 대상','정상 / 비정상','정상 / 의심·병적'],['학습·검증 범위','다기관 학습 + 외부 병원 검증','CTU 내부 반복 평가'],['모델','SE-ResNet50 + 7개 특징','36개 특징 TabICL의 확률 통합']];
const tb=s.tables.add({rows:5,columns:3,left:110,top:495,width:1700,height:340,columnWidths:[340,680,680],values:rows});for(let r=0;r<5;r++)for(let c=0;c<3;c++){const a=tb.getCell(r,c);a.fill=r===0?navy:r%2?'#F0F3F9':'#FFFFFF';a.text.style={typeface:r===0?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:30,color:r===0?'#FFFFFF':'#323232',bold:r===0,verticalAlignment:'middle'};}
text(s,'수치상 0.031 높지만, 같은 자료·정답으로 비교한 결과는 아닙니다.',110,870,1700,65,37,green,true);
text(s,'현재 주장할 수 있는 것: CTU 내부에서 두 집단을 구별하는 성능을 확인. 외부 병원 성능은 추가 검증 필요.',110,950,1700,65,28,grey);
s.speakerNotes.text='근거: 첨부 Park et al.(2025) DOI10.1038/s41598-025-02849-4 p.3–7; ctg_ml/runs/all_steps_20261107/binary_reinterpretation_20261108/metrics.csv. Our AUROC0.911134...is mean across3 repeated5fold OOF evaluations. Paper internal.880; external.862,.895,.862. Arithmetic difference.031 is descriptive, not a paired performance improvement. Labels and units differ. No claim of statistical significance or superiority.';
const times=[20,40,35,55,50,50,45,55,55,60,45,45];
const scripts=[
 '오늘은 CTG 파형을 AI로 판독하는 연구의 현재 결과와 다음 방향을 설명드리겠습니다. 먼저 선행 논문을 살펴보고, 우리가 가진 CTU 데이터로 무엇을 확인할 수 있는지 구분하겠습니다.',
 'CTG는 두 신호를 함께 보는 검사입니다. FHR은 태아 심박수이고, UC는 자궁수축입니다. 위아래 파형에서 같은 시간 지점을 비교합니다. 수축이 올라간다고 심박수도 올라야 하는 것은 아닙니다. 심박수의 기본 수준, 작은 변동, 감속과 회복 양상을 함께 보는 것이 핵심입니다.',
 '참고한 논문은 2025년 Scientific Reports에 발표된 국내 다기관 연구입니다. 공동 제1저자는 Chang Eun Park와 Byungjin Choi이며, 교신저자는 Miran Kim과 Hye Jin Chang입니다. 왼쪽은 논문 첫 페이지 원본입니다. 이 연구는 짧은 CTG 구간의 이상을 AI가 구별할 수 있는지를 다뤘습니다.',
 '이 논문에서는 14개 병원의 2만2천여 분만 기록을 사용했습니다. 의료진이 각 5분 구간을 정상 또는 비정상으로 판독했고, 파형과 7개 특징을 SE-ResNet50으로 학습했습니다. 내부 AUROC는 0.880, 외부 병원에서도 0.862에서 0.895였습니다. AUROC는 두 집단의 구별 능력이며, 0.5는 무작위 수준, 1은 완벽한 구별입니다. 정확도 88퍼센트라는 뜻은 아닙니다.',
 '우리 데이터의 중요한 차이는 정답이 붙은 단위입니다. CTU 전문가 판독은 개별 5분이 아니라 Step 단위입니다. Step1과2는 각각 약30분, Step3은 분만2기 구간입니다. 현재는 549개 기록에서1,268개 Step 구간을 평가합니다. 하나의 기록에서 여러 구간이 나오므로1,268명의 환자는 아닙니다. 없는5분 정답을 만들어 평가하지 않습니다.',
 '우리 기준 모델은 파형에서36개 요약값을 추출해 TabICL이라는 표 형태 정보 분석 모델에 넣습니다. 같은 기록이 학습과 시험에 함께 들어가지 않도록 나누고, 시험 대상을 바꾸어 반복합니다. 현재 목표는 각Step에 대한 정상, 의심, 병적 판독입니다. 모델이 보지 않은 기록에서도 맞히는지 확인하는 과정입니다.',
 '이것은 전문가와 기존 모델이 모두 병적으로 분류한 CTU1101의 실제 예시입니다. 파형에서 반복해서 깊게 내려갔다 회복하는 부분을 볼 수 있습니다. 다만 이 한 장만으로 의료진의 구체적인 판단 근거를 확정할 수는 없습니다. 중요한 점은 평균 심박수 하나만 보지 않고 시간에 따른 변화까지 살펴야 한다는 것입니다.',
 '전체Step을 학습하면 정확도는72.61퍼센트에서74.21퍼센트로 올랐습니다. 그러나 두 오류를 분리해서 보면 의미가 다릅니다. 병적을 놓친 누락은72.3개에서81.3개로 늘었고, 정상이나 의심을 병적으로 분류한 오탐은64.7개에서37개로 줄었습니다. 정확도가 올랐다고 바로 더 안전한 모델이라고 할 수 없는 이유입니다.',
 '정상과 의심·병적 두 집단으로 나누어 보면 전체 정확도는83.31퍼센트, AUROC는0.911입니다. 의심과 병적의 확률을 합쳐 평가한 결과이며, 이진 전용 모델을 새로 학습한 결과는 아닙니다. 3분류 정확도74.21퍼센트와는 문제 자체가 달라 개선 폭으로 비교하면 안 됩니다. 현재는Step단위에서 두 집단을 구별하는 성능을 확인한 것입니다.',
 '우리 AUROC0.911은 논문의 내부 시험0.880보다 수치상0.031 높습니다. 하지만 논문은 직접 판독한5분의 정상과 비정상을 구분했고, 우리는Step판독의 정상과 의심·병적을 나눴습니다. 자료 규모와 검증 방식도 다릅니다. 따라서 더 우수하다고 결론 내릴 수는 없습니다. 발표에서는 CTU내부 구별 성능을 확인했고, 외부 자료 검증이 필요하다고 설명하는 것이 정확합니다.',
 '기존 모델 외에도 네 방향을 실험했습니다. 결측과 검출 처리를 바꾸고, 시간 변화와 원본 파형을 학습하고, 사전학습 정보를 결합하고, 전문가별 의견도 활용했습니다. 일부 개선은 있었지만 병적 누락과 오탐을 함께 안정적으로 줄인 방법은 아직 확인하지 못했습니다. 다음 실험에서도 이 두 오류를 함께 보겠습니다.',
 '현재 확인한 것은Step별 판독을 예측하는 성능입니다. 남은 과제는 병적 누락과 오탐을 함께 줄이는 것입니다. 향후에는 논문처럼5분별 의료진 판독을 확보한 후 시간별 예측을 검증하려고 합니다. 지금의 수치를 실시간 알림 성능으로 주장하지 않고, 라벨 확보와 외부 검증을 거쳐 다음 단계로 진행하겠습니다.'
];
const plan=[];let elapsed=0;
for(let i=0;i<keep.length;i++){const sl=keep[i];for(const sh of [...sl.shapes.items])if(/^\d{2} \/ \d{2}$/.test(sh.text.toString().trim()))sl.shapes.deleteById(sh.id);text(sl,`${String(i+1).padStart(2,'0')} / 12`,1660,1020,160,40,24,grey);sl.speakerNotes.text=`[10분 발표본 · 권장 ${times[i]}초 · 누적 ${Math.floor((elapsed+times[i])/60)}분 ${(elapsed+times[i])%60}초]\n${scripts[i]}\n\n[상세 근거 및 제한]\n${sl.speakerNotes.text}`;plan.push({slide:i+1,seconds:times[i],start:elapsed,script:scripts[i]});elapsed+=times[i];}
await fs.writeFile('ten-minute-speaking-plan.json',JSON.stringify({total_seconds:elapsed,transition_buffer_seconds:600-elapsed,slides:plan},null,2));
await fs.mkdir('ten-minute-preview',{recursive:true});for(let i=0;i<keep.length;i++)await fs.writeFile(`ten-minute-preview/${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await(await p.export({slide:keep[i],format:'png',scale:.75})).arrayBuffer()));
await(await PresentationFile.exportPptx(p)).save('ten-minute-candidate.pptx');console.log(JSON.stringify({slides:keep.length,seconds:elapsed,tables:keep.map((s,i)=>s.tables.items.length?i+1:null).filter(Boolean),charts:keep.map((s,i)=>s.charts.items.length?i+1:null).filter(Boolean)}));

