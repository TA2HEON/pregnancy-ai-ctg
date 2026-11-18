import fs from 'node:fs/promises';
import path from 'node:path';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_research_experiments_20261108.pptx'));
const navy='#001CA0',grey='#525F73',green='#167C70',amber='#AB7000';
const root=path.resolve('../../..');const metrics=JSON.parse(await fs.readFile(path.join(root,'runs/all_steps_20261107/summary.json'),'utf8'));
function txt(s,t,x,y,w,h,size=36,color='#323232',bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:size,color,bold,verticalAlignment:'middle'};a.text.insets=0;return a;}
function box(s,t,x,y,w,h,color=navy,size=37){const a=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:color,line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:'Gmarket Sans Medium',fontSize:size,color:'#FFFFFF',alignment:'center',verticalAlignment:'middle'};return a;}
function page(title,idx){const s=p.slides.items[6].duplicate();s.moveTo(idx);for(const x of [...s.shapes.items])s.shapes.deleteById(x.id);for(const x of [...s.images.items])if(x.position.height>30)s.images.deleteById(x.id);for(const x of [...s.tables.items])s.tables.deleteById(x.id);txt(s,title,110,46,1700,100,56,navy,true);txt(s,`${String(idx+1).padStart(2,'0')} / 30`,1660,1020,160,40,24,grey);return s;}
function table(s,rows,y,h,widths,size=32){const tb=s.tables.add({rows:rows.length,columns:rows[0].length,left:110,top:y,width:1700,height:h,columnWidths:widths,values:rows});for(let r=0;r<rows.length;r++)for(let c=0;c<rows[r].length;c++){let ce=tb.getCell(r,c);ce.fill=r===0?navy:r%2?'#F0F3F9':'#FFFFFF';ce.text.style={typeface:r===0?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:size,color:r===0?'#FFFFFF':'#323232',bold:r===0,verticalAlignment:'middle'};}return tb;}
let s=page('Step별 판독 성능을 따로 확인한 결과',19);
txt(s,'Step 2만 학습한 모델 → 전체 Step을 학습한 모델 · 모두 36개 특징',110,180,1700,80,36,navy,true);
const rows=[['평가 구간','정확도 (%)','병적 누락','병적 오탐','해석']];
for(const [k,n,pat,comment] of [[1,513,35,'오탐 감소\n누락 증가'],[2,468,62,'오탐 감소\n누락 증가'],[3,287,54,'누락·오탐\n모두 감소']]){const a=metrics.step2_only36[`step${k}`],b=metrics.all_steps36[`step${k}`];rows.push([`Step ${k} · ${n}구간\n병적 ${pat}구간`,`${(a.accuracy*100).toFixed(2)} → ${(b.accuracy*100).toFixed(2)}`,`${a.path_fn.toFixed(1)} → ${b.path_fn.toFixed(1)}`,`${a.path_fp.toFixed(1)} → ${b.path_fp.toFixed(1)}`,comment]);}
table(s,rows,300,440,[340,380,330,330,320],32);
txt(s,'전체 정확도 72.61% → 74.21% · 누락 72.3 → 81.3 · 오탐 64.7 → 37.0',110,785,1700,80,37,navy,true);
txt(s,'전체 정확도와 오탐은 개선됐지만, Step 1·2의 병적 누락 증가가 남아 있습니다.',110,880,1700,70,34,amber,true);
txt(s,'549개 기록의 1,268개 Step 구간, 동일 분할의 3회 반복 평균. 기존 저장 결과이며 이번에 새로 학습한 수치가 아닙니다.',110,960,1700,50,25,grey);
s.speakerNotes.text='출처: ctg_ml/runs/all_steps_20261107/comparison.csv, summary.json, protocol.json, audit.json. 각 Step 원래 판독을 사용하며 5분으로 라벨을 복제하지 않는다. 3회 반복 5분할, 같은 기록의 모든 Step은 같은 fold. Step3 287개이며 분모가 Step1/2와 다르다. 누락/오탐은 반복 평균 Step 구간 수이고 독립 환자 건수가 아니다. 기존 모델은 Step2로만 학습했지만 모든 Step의 동일 held-out 구간에 적용하여 비교했다. 새로 시행한 재학습이나 5분별 성능으로 해석하지 않는다.';
s=page('향후 5분 단위 판독 연구의 근거 논문',25);
txt(s,'Park 등 · Scientific Reports (2025) 15:19617',110,180,1700,60,35,navy,true);
const cards=[['14개 병원','22,522건의 분만 기록'],['5분 단위','각 구간에 의료진이 직접 판독'],['정상 / 비정상','2분류 예측 과제']];cards.forEach((v,i)=>{box(s,v[0],110+i*580,280,540,90,navy,44);txt(s,v[1],110+i*580,390,540,85,31);});
txt(s,'라벨',110,520,210,70,37,navy,true);txt(s,'전문의 2명이 독립 판독하고, 불일치는 선임 전문의가 최종 결정',350,520,1460,80,34);
txt(s,'모델',110,620,210,70,37,navy,true);txt(s,'FHR·UC 파형 + 7개 시계열 특징을 SE-ResNet50에 결합',350,620,1460,80,34);
table(s,[['평가','내부 시험','외부 병원 1','외부 병원 2','외부 병원 3'],['AUROC','0.880','0.862','0.895','0.862']],745,145,[340,340,340,340,340],32);
txt(s,'AUROC는 정상·비정상을 구별하는 성능 지표이며, 0.880은 “정확도 88%”를 뜻하지 않습니다.',110,915,1700,60,28,amber,true);
txt(s,'논문: Automated interpretation of cardiotocography using deep learning in a nationwide multicenter study',110,977,1700,35,21,grey);
s.speakerNotes.text='Park CE, Choi B, et al. Automated interpretation of cardiotocography using deep learning in a nationwide multicenter study. Scientific Reports 15,19617(2025). DOI https://doi.org/10.1038/s41598-025-02849-4 . 첨부 PDF p.1–3, p.4–7. 22,522 deliveries after exclusions. Development/internal from11 hospitals, external3 hospitals; delivery-level8:1:1 split. 5min independent normal/abnormal labels, two board-certified obstetricians and senior adjudication. Input PNG-extracted0.5Hz FHR/UC, >1min missing stretches excluded; SE-ResNet50 + seven time-series features chosen on validation. Internal AUROC.880, PRC.625; external AUROC.862,.895,.862, PRC.553,.615,.601. Different labels, frequency, cohort, binary vs3class and external validation prevent direct numeric comparison to CTU. These figures are the paper results, not our model results.';
s=page('현재 Step 평가와 향후 5분 연구의 구분',26);
box(s,'현재 수행 · Step별 판독 예측',110,210,810,85,navy,38);box(s,'향후 계획 · 5분별 판독 자료 확보',1000,210,810,85,green,36);
['Step 1','Step 2','Step 3'].forEach((t,i)=>box(s,t,110+i*275,365,255,100,navy,35));
for(let i=0;i<5;i++)box(s,'5분',1000+i*164,365,150,100,green,32);
txt(s,'CTU의 각 Step에 붙은 정답을 사용\n정상·의심·병적 3분류를 평가\nStep 안의 위험 시작 시점은 알 수 없음',110,515,810,180,34);
txt(s,'각 5분을 의료진이 새로 판독\n라벨·예측 갱신·알림 기준을 먼저 정의\n시점별 누락·오경보·지연을 별도 검증',1000,515,810,180,34);
txt(s,'근거의 범위',110,755,300,70,38,navy,true);txt(s,'논문은 짧은 구간 판독 연구의 가능성을 뒷받침합니다.\n논문도 실시간 임상 효과는 미검증이며 전향적 검증이 필요하다고 명시합니다.',460,750,1350,110,33);
txt(s,'연구 계획 문장: “5분 단위 전문가 판독을 확보한 후, 시간별 예측과 알림의 유효성을 평가한다.”',110,895,1700,85,33,green,true);
txt(s,'5분은 향후 연구 단위의 후보입니다. 현재 검증 완료된 알림 간격이나 현재 모델 성능으로 주장하지 않습니다.',110,980,1700,35,24,grey);
s.speakerNotes.text='근거: 첨부 s41598-025-02849-4.pdf, p.3 Outcome labeling, p.7 Discussion/limitations. DOI https://doi.org/10.1038/s41598-025-02849-4 . 논문은 retrospective 연구로 real-time clinical effectiveness 미검증을 명시하고 continuous time-series interpretation과 prospective study를 후속 방향으로 제안한다. 사용자 요청2026-11-08: 현재5분별 모델예측 중단, Step별 결과만 제시,5분은 향후 연구 근거로만 사용. CTU Step 라벨을5분에 복제하는 방식은 현재 정식 분석에 포함하지 않으며 불완전한 탐색실험은 중단 상태. 향후5분 라벨의 정상/비정상 정의는 기존 CTU3class와 별도 합의가 필요하다.';
const last=p.slides.items[p.slides.items.length-1];last.speakerNotes.text+='\n향후5분 단위 판독 연구 근거: Park et al.(2025),Scientific Reports15:19617,https://doi.org/10.1038/s41598-025-02849-4. 현재 결과는 Step 단위. 5분별 예측 및 알림 성능 미검증.';
for(const sh of last.shapes.items){if(sh.text.toString().startsWith('근거: NICE'))sh.text='근거: NICE·FIGO, CTU-UHB 전문가 주석, 로컬 Step 평가, Park 등(2025)의 5분 판독 연구. 상세 출처는 발표자 노트';}
for(let i=0;i<p.slides.items.length;i++)for(const sh of p.slides.items[i].shapes.items)if(/^\d{2} \/ (27|30)$/.test(sh.text.toString().trim()))sh.text=`${String(i+1).padStart(2,'0')} / 30`;
await fs.mkdir('step-paper-preview',{recursive:true});for(const i of [19,25,26,29])await fs.writeFile(`step-paper-preview/slide-${i+1}.png`,new Uint8Array(await(await p.export({slide:p.slides.items[i],format:'png',scale:.75})).arrayBuffer()));
await(await PresentationFile.exportPptx(p)).save('step-paper-candidate.pptx');console.log('slides',p.slides.items.length);
