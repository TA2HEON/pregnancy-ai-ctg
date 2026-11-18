import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_visual_guide_20261107.pptx'));
const s=p.slides.items[6].duplicate();
s.moveTo(7);
console.log('new position',p.slides.items.findIndex(x=>x.id===s.id),p.slides.items.map(x=>x.index));
for(const x of [...s.shapes.items])s.shapes.deleteById(x.id);
for(const x of [...s.images.items])if(x.position.height>30)s.images.deleteById(x.id);
for(const x of [...s.tables.items])s.tables.deleteById(x.id);
function txt(t,x,y,w,h,sz=28,color='#323232',bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:sz,color,bold,verticalAlignment:'middle'};a.text.insets=0;return a;}
txt('CTG 4가지 지표의 상세 기준',110,46,1700,100,60,'#001CA0',true);
txt('NICE 분만 중 기준 · 각 칸의 조건은 “또는”으로 읽습니다 · 심박수 단위: bpm',110,163,1700,55,30,'#525F73');
const rows=[
 ['지표','White · 정상 소견','Amber · 주의 소견','Red · 위험 소견'],
 ['자궁수축','10분에 5회 미만','10분에 5회 이상으로 휴식 감소\n또는 과긴장(hypertonus)','별도 Red 기준 없음'],
 ['기저 심박수','안정적인 110~160','분만 시작 / 1시간 전 평가 대비\n20 이상 증가, 또는 100~109*\n또는 기저선 판단 불가','100 미만 또는 160 초과'],
 ['변이성','5~25','5 미만이 30~50분 지속\n또는 25 초과가 10분 이하 지속','5 미만이 50분 초과 지속\n또는 25 초과가 10분 초과 지속\n또는 정현파 패턴'],
 ['감속','없음 / 조기 감속\n또는 위험 특징으로 진행하지\n않는 가변성 감속','위험 특징이 있는 가변성 감속:\n반복적이면 30분 미만\n비반복적이면 30분 초과','위험 특징의 반복 가변성 >30분\n또는 후기 감속 / 급성 서맥\n또는 단일 연장 감속 ≥3분']
];
let y=235;
const heights=[65,105,140,140,155];
for(let r=0;r<rows.length;r++){const tb=s.tables.add({rows:1,columns:4,left:110,top:y,width:1700,height:heights[r],columnWidths:[235,415,525,525],values:[rows[r]]});for(let c=0;c<4;c++){const a=tb.getCell(0,c);a.fill=r===0?['#001CA0','#EDF1F5','#FFEDC1','#FBE0DB'][c]:c===0?'#EDF0F8':'#FFFFFF';a.text.style={typeface:r===0||c===0?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:r===0?30:28,color:r===0&&c===0?'#FFFFFF':'#323232',bold:r===0||c===0,verticalAlignment:'middle'};}y+=heights[r];}
txt('반복적 = 수축의 50% 초과에서 발생. 위험 특징 = 60초 초과, 감속 중 변이성 감소, 기저선 복귀 지연/실패,\n기존 어깨 모양 소실(감속 전후 일시적 상승이 사라짐). 후기 감속은 지속시간·반복 여부와 무관하게 Red.',110,850,1700,75,25,'#525F73');
txt('* 100~109가 분만 내내 안정적이고 변이성이 정상이며 가변성·후기 감속이 없으면 통상적 관찰 가능.\n출처: NICE NG229 1.4.12–1.4.24 (2026-11-07 확인). CTU의 과거 FIGO 기반 라벨과 구분합니다.',110,932,1700,70,24,'#525F73');
txt('08 / 23',1660,1020,160,40,24,'#525F73');
s.speakerNotes.text='NICE NG229 Recommendations https://www.nice.org.uk/guidance/ng229/chapter/Recommendations\n확인일 2026-11-07. 1.4.12, 1.4.15–16, 1.4.18, 1.4.21–24. 2025년 11월 개정: 후기 감속은 지속시간/반복 여부와 관계없이 red. 사용자 초안의 비반복적 위험 가변성 감속 <30분은 원문에 따라 >30분으로 정정.\n기저선은 안정적인 10분에서 가속/감속을 제외한 평균. 변이성은 수축 사이 1분에서 가속/감속을 제외한 최고-최저 차이. 관찰시간이 짧다고 정상으로 간주하지 않으며, 전체 임상상과 위험요인을 함께 평가한다. 정확히 30분인 경계는 원문이 <30 / >30으로 제시하므로 자의적인 등호를 추가하지 않았다.';
for(let i=0;i<p.slides.items.length;i++){for(const sh of p.slides.items[i].shapes.items){if(/^\d{2} \/ (22|23)$/.test(sh.text.toString().trim()))sh.text=`${String(i+1).padStart(2,'0')} / 23`;}}
await fs.mkdir('criteria-preview',{recursive:true});
for(const i of [6,7,8])await fs.writeFile(`criteria-preview/slide-${i+1}.png`,new Uint8Array(await(await p.export({slide:p.slides.items[i],format:'png',scale:.75})).arrayBuffer()));
await(await PresentationFile.exportPptx(p)).save('criteria-candidate.pptx');
console.log('exported',p.slides.items.length);
