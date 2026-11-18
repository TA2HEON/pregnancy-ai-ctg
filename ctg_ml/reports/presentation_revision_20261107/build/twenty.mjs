import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_beginner_visual_20261108.pptx'));
const src=[...p.slides.items],order=[1,3,28,29,6,7,9,10,11,12,13,15,18,22,23,30,25,26,31,33],slides=order.map(n=>src[n-1]);
for(const s of [...p.slides.items])if(!slides.some(x=>x.id===s.id))s.delete();for(let i=0;i<slides.length;i++)slides[i].moveTo(i);
const blue='#001CA0',grey='#525F73',green='#167C70',red='#C54734';
function text(s,t,x,y,w,h,z=35,c='#323232',bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:z,color:c,bold,verticalAlignment:'middle'};a.text.insets=0;return a;}
function box(s,t,x,y,w,h,c=blue,z=37){const a=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:c,line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:'Gmarket Sans Medium',fontSize:z,color:'#FFFFFF',alignment:'center',verticalAlignment:'middle'};return a;}
function clear(s,title,charts=false){for(const x of [...s.shapes.items])s.shapes.deleteById(x.id);for(const x of [...s.tables.items])s.tables.deleteById(x.id);if(!charts)for(const x of [...s.charts.items])s.charts.deleteById(x.id);for(const x of [...s.images.items])if(x.position.height>30)s.images.deleteById(x.id);text(s,title,110,46,1700,100,54,blue,true);}
function table(s,v,x,y,w,h,widths,z=30){const t=s.tables.add({rows:v.length,columns:v[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values:v});for(let r=0;r<v.length;r++)for(let c=0;c<v[r].length;c++){let a=t.getCell(r,c);a.fill=r===0?blue:r%2?'#F0F3F9':'#FFFFFF';a.text.style={typeface:r===0?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:z,color:r===0?'#FFFFFF':'#323232',bold:r===0,verticalAlignment:'middle'};}return t;}
for(const sh of slides[4].shapes.items){const t=sh.text.toString();if(t==='한 기록을 시간 순서대로 나누어 평가합니다'){sh.text='원본 552개 기록 · 기존 Step 2는 468개 · 전체 Step은 549개 기록의 1,268구간';sh.text.style={typeface:'Gmarket Sans Bold',fontSize:31,color:blue};}}
for(const sh of slides[6].shapes.items)if(sh.text.toString().startsWith('NICE 분만 중 기준')){sh.text='전체 판정: 정상 = 모두 White / 의심 = Amber 1개 / 병적 = Red 1개 이상 또는 Amber 2개 이상';sh.text.style={typeface:'Gmarket Sans Medium',fontSize:27,color:grey};}
let s=slides[8];clear(s,'UC 신호 문제와 결측 처리 결과를 함께 보면',true);
for(let i=0;i<s.charts.items.length;i++)s.charts.items[i].position={left:110+i*900,top:250,width:800,height:355};
text(s,'CTU 1092 · 수축 변화가 보이는 신호',110,175,800,70,32,blue,true);text(s,'CTU 1188 · 일정값이 이어지는 신호',1010,175,800,70,32,red,true);
text(s,'같은 축으로 비교한 원본 예시. 일정값을 곧바로 “수축 없음”으로 판단하지 않습니다.',110,625,1700,55,29,grey);
table(s,[['Step 2 · 10회 평균','정확도','병적 누락','병적 오탐'],['기존 36개 모델','73.23%','33.0','17.9'],['UC 결측 처리','73.46%','32.7','17.1']],110,705,1700,210,[650,350,350,350],31);
text(s,'468건 중 129건은 UC 품질 의심. 평균은 소폭 개선했지만 기존에 맞힌 병적의 추가 누락은 회당 1.0건.',110,950,1700,65,27,grey);
s.speakerNotes.text+='\n결측 처리 성능출처 ctg_ml/runs/uc_missing_20261104/summary.json. 기존Step2468,10회평균. 전체Step1268성능과 분모/반복이 다름. 추가누락1.0,새발견1.3. 품질의심129는5분이상동일값유지 기준이며 고장확정 아님. 그림은기존소스의1092 45~50분,1188 30~35분이다.';
for(const sh of slides[9].shapes.items)if(sh.text.toString().includes('36개 요약값')){sh.text='Step별 파형의 36개 요약값을 TabICL 모델로 분류';sh.text.style={typeface:'Gmarket Sans Bold',fontSize:38,color:blue};}
async function figure(s,file){const b=await fs.readFile(file);s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',position:{left:90,top:340,width:1740,height:555},fit:'contain',alt:'원본 CTU Step2 FHR와 UC 파형 좌우 비교, 보간과 평활화 없음'});}
s=slides[10];clear(s,'정상과 의심 사례를 나란히 비교');
text(s,'CTU 1092 · 전문가 정상 / 모델 정상',110,185,820,75,33,green,true);text(s,'CTU 1103 · 전문가 의심 / 모델 의심',1010,185,800,75,33,'#AB7000',true);
text(s,'전문가 표: 정상 8 · 의심 1 · 병적 0',110,265,820,50,27,grey);text(s,'전문가 표: 정상 2 · 의심 6 · 병적 1',1010,265,800,50,27,grey);await figure(s,'normal_suspicious.png');
text(s,'기본 심박수뿐 아니라 작은 변동과 지속시간도 함께 확인합니다. 이 그림은 개별 판독 근거를 확정한 주석이 아닙니다.',110,930,1700,75,27,blue);
s.speakerNotes.text='기존Step2 seed101 OOF사례 CTU1092정상일치/1103의심일치. 전문가표는기존검증슬라이드. 원본4Hz를같은축에직접그림,보간평활화없음. 데이터 read_record + runs/all_steps_20261107/manifest.csv Step2경계. 전체Step확장모델의새예측으로표현하지않는다. 1103의개별의사판독근거는미제공.';
s=slides[11];clear(s,'병적을 맞힌 사례와 놓친 사례를 함께 비교');
text(s,'CTU 1101 · 전문가 병적 / 모델 병적',110,185,820,75,33,green,true);text(s,'CTU 1109 · 전문가 병적 / 모델 의심',1010,185,800,75,33,red,true);
text(s,'전문가 표: 정상 0 · 의심 3 · 병적 6',110,265,820,50,27,grey);text(s,'전문가 표: 정상 0 · 의심 4 · 병적 5',1010,265,800,50,27,grey);await figure(s,'pathological_cases.png');
text(s,'왼쪽은 반복되는 큰 하강, 오른쪽은 전문가 의견이 더 갈린 사례입니다. 오른쪽은 병적 누락에 해당합니다.',110,930,1700,75,29,blue);
s.speakerNotes.text='기존36특징 Step2 seed101 OOF사례1101병적맞힘/1109병적을의심으로누락. 원본4Hz같은50–200bpm축과UC0–200. 전문가표원본검증. 전문가의견차이가오답의인과원인이라는주장아님. UC결측과숫자0을구분하며 부족구간에서수축시점해석제한. 새실험수치아님.';
for(const sh of slides[12].shapes.items)if(sh.text.toString().startsWith('과반수 합의'))sh.text='참고: 현재 이진 성능은 기존 3분류 정답을 통합한 평가입니다. 전문가 표를 이진으로 다시 집계한 결과와 구분합니다.';
s=slides[15];clear(s,'우리 AUROC와 논문 수치를 함께 비교');
box(s,'논문 · 내부 시험',110,210,800,85);box(s,'우리 CTU · 내부 반복 평가',1010,210,800,85,green);
text(s,'AUROC 0.880',110,340,800,100,64,blue,true);text(s,'AUROC 0.911',1010,340,800,100,64,green,true);
table(s,[['비교 조건','논문','우리 CTU 연구'],['정답과 단위','5분별 정상 / 비정상','Step별 정상 / 의심·병적'],['모델','SE-ResNet50 + 7개 특징','36개 특징 TabICL의 확률 통합'],['검증','내부 시험 + 외부 3개 병원','동일 CTU 내부 반복 평가']],110,505,1700,315,[340,680,680],31);
text(s,'수치상 0.031 높지만, 동일 조건에서 더 우수하다고 입증한 결과는 아닙니다.',110,860,1700,80,35,green,true);
text(s,'AUROC는 구별 능력, 정확도는 정한 기준에서 맞힌 비율입니다. 3분류 74.21%와 이진 83.31%도 같은 과제가 아닙니다.',110,960,1700,55,25,grey);
s.speakerNotes.text='논문DOI10.1038/s41598-025-02849-4,p.3–7. 우리수치runs/all_steps_20261107/binary_reinterpretation_20261108/metrics.csv. .911134평균 vs논문.880 수치차이.031은설명값이며paired비교나유의성검정아님. 판독정의,데이터단위,자료,모델,검증조건이다름. 이진전용재학습아님.';
s=slides[18];clear(s,'다음 단계는 판독 자료와 검증 기준을 갖추는 것');
const steps=[['1. 현재 오류 확인','Step별 반복 오답과\n신호 품질을 검토'],['2. 향후 5분 라벨 확보','의료진이 구간별로 판독\n위험 시작·종료도 표시'],['3. 새로운 자료로 검증','시간별 누락·오경보·지연\n외부 병원 성능 확인']];
steps.forEach((v,i)=>{box(s,v[0],110+i*580,285,540,100,i===1?green:blue,35);text(s,v[1],110+i*580,450,540,160,35);});
text(s,'임상정보를 쓴다면?',110,705,500,75,42,blue,true);text(s,'분만 중 알 수 있는 정보만 입력\n출생 후 pH·Apgar는 검증 결과로 구분',700,690,1110,130,37);
text(s,'현재는 Step별 평가입니다. 논문은 향후 5분 단위 연구의 근거이며, 실시간 알림 효과를 검증한 결과는 아닙니다.',110,925,1700,85,29,grey);
s.speakerNotes.text='향후계획. 논문p.7은실시간임상효과미검증과전향적평가필요를명시. 사용자요청으로현재5분모델예측중단. CTUStep정답을5분에복제하지않는다. 임상정보는예측시점가용성검토;출생후pH/Apgar입력은누출. 외부검증현재미수행.';
const times=[15,25,25,35,30,25,35,30,25,25,30,30,20,35,30,30,20,35,30,20];
const cues=['발표 목표만 소개','FHR과UC의뜻,같은시간축','첫페이지와주저자/학술지','5분라벨,SE-ResNet50,AUROC뜻','원본기록수와Step단위정답','같은기저선이어도변동이다름','표를읽지말고숫자와지속시간을함께본다는핵심','UC와감속의시점관계','품질문제와작은개선,추가누락','기록별분할과36개특징','좌우공통축에서기저선/변동을비교','같은병적라벨이어도맞힘과누락이있음','최다득표와이진표재집계의차이','정확도상승과누락증가를동시에설명','이진정확도83.31%,AUROC.911;재학습아님','수치상높지만조건이다름','네방향만짚고세부알고리즘은생략','구간변화는오탐감소/누락증가,전문가결합은반대','라벨확보와외부검증,임상정보누출방지','현재결과와향후목표를구분'];
let elapsed=0;for(let i=0;i<slides.length;i++){const sl=slides[i];for(const sh of [...sl.shapes.items])if(/^\d{2} \/ \d{2}$/.test(sh.text.toString().trim()))sl.shapes.deleteById(sh.id);text(sl,`${String(i+1).padStart(2,'0')} / 20`,1660,1020,160,40,24,grey);elapsed+=times[i];sl.speakerNotes.text=`[10분 발표·권장${times[i]}초·누적${Math.floor(elapsed/60)}분${elapsed%60}초]\n발표 핵심: ${cues[i]}\n상세 표의 모든 수치를 읽지 말고 위 핵심을 설명합니다.\n\n${sl.speakerNotes.text}`;}
await fs.mkdir('twenty-preview',{recursive:true});for(let i=0;i<slides.length;i++)await fs.writeFile(`twenty-preview/${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await(await p.export({slide:slides[i],format:'png',scale:.75})).arrayBuffer()));
await(await PresentationFile.exportPptx(p)).save('twenty-candidate.pptx');console.log(JSON.stringify({slides:slides.length,seconds:elapsed,tables:slides.map((s,i)=>s.tables.items.length?i+1:null).filter(Boolean),charts:slides.map((s,i)=>s.charts.items.length?i+1:null).filter(Boolean)}));
