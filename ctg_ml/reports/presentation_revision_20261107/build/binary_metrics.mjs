import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_step_results_and_paper_20261108.pptx'));
const summary=JSON.parse(await fs.readFile('../../../runs/all_steps_20261107/binary_reinterpretation_20261108/summary.json','utf8')).data.filter(x=>x.method==='all_steps36');
const s=p.slides.items[6].duplicate();s.moveTo(20);
for(const x of [...s.shapes.items])s.shapes.deleteById(x.id);for(const x of [...s.images.items])if(x.position.height>30)s.images.deleteById(x.id);for(const x of [...s.tables.items])s.tables.deleteById(x.id);
function text(t,x,y,w,h,size=35,color='#323232',bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:size,color,bold,verticalAlignment:'middle'};a.text.insets=0;return a;}
text('Step별 이진 평가: 정확도와 AUROC',110,46,1700,100,56,'#001CA0',true);
text('정상 대 의심·병적 · 전체 Step을 학습한 기존 36개 특징 모델',110,180,1700,65,37,'#001CA0',true);
const rows=[['평가 구간','정상 / 의심·병적','정확도','AUROC','민감도¹','특이도²']];
for(const k of [1,2,3,0]){const v=summary.find(v=>v.step===k);rows.push([k?`Step ${k}`:'전체',`${v.normal} / ${v.non_normal}`,`${(v.accuracy*100).toFixed(2)}%`,v.auroc.toFixed(3),`${(v.sensitivity*100).toFixed(2)}%`,`${(v.specificity*100).toFixed(2)}%`]);}
const tb=s.tables.add({rows:5,columns:6,left:110,top:285,width:1700,height:430,columnWidths:[230,410,265,265,265,265],values:rows});
for(let r=0;r<5;r++)for(let c=0;c<6;c++){const ce=tb.getCell(r,c);ce.fill=r===0?'#001CA0':r===4?'#E4F2EC':r%2?'#F0F3F9':'#FFFFFF';ce.text.style={typeface:r===0||r===4?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:31,color:r===0?'#FFFFFF':'#323232',bold:r===0||r===4,verticalAlignment:'middle'};}
text('의심·병적 확률 = P(의심) + P(병적) · 0.5 이상이면 의심·병적으로 분류',110,750,1700,65,33,'#001CA0',true);
text('AUROC는 임계값 전반의 구별 능력입니다. 정확도·민감도·특이도는 고정 임계값 0.5에서 계산했습니다.',110,827,1700,65,28);
text('¹ 의심·병적을 찾아낸 비율  ² 정상을 정상으로 분류한 비율. 동일 3회 반복 5분할의 평균이며 5분별 예측은 아닙니다.',110,900,1700,50,25,'#525F73');
text('이진 전용 재학습이 아닌 3분류 확률의 이진 평가. CTU 등급 통합은 논문의 정상/비정상 정의와 달라 직접 비교 불가.',110,962,1700,50,25,'#AB7000');text('21 / 31',1660,1020,160,40,24,'#525F73');
s.speakerNotes.text='출처: ctg_ml/runs/all_steps_20261107/repeat_01~03/oof.npz; binary_reinterpretation_20261108/metrics.csv,summary.json. y_binary=(original unique-plurality3class y>0). Score=P1+P2. Threshold.5 prespecified, no test optimization. Same three repeat group folds. No binary expert re-vote and no binary-only retraining. All1268 Step windows(549 records): normal554/non-normal714. AUROC is calculated separately per repeat then averaged; not AUC of hard labels. Internal reused CTU dataset, no external validation. Paper independent5min binary morphology labels and SE-ResNet50 are not directly comparable.';
for(let i=0;i<p.slides.items.length;i++)for(const sh of p.slides.items[i].shapes.items)if(/^\d{2} \/ (30|31)$/.test(sh.text.toString().trim()))sh.text=`${String(i+1).padStart(2,'0')} / 31`;
await fs.writeFile('binary-preview.png',new Uint8Array(await(await p.export({slide:s,format:'png',scale:.75})).arrayBuffer()));
await(await PresentationFile.exportPptx(p)).save('binary-candidate.pptx');
