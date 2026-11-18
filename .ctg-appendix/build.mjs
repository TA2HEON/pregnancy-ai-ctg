import fs from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
process.env.RUNTIME_NODE_MODULES='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-778-0_26.1110.778.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const skill='C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1110.11258/skills/presentations';
const {importRuntimeModule}=await import(pathToFileURL(skill+'/container_tools/runtime_helpers.mjs').href);
const {Presentation,PresentationFile}=await importRuntimeModule('@oai/artifact-tool');
const p=Presentation.create({slideSize:{width:1920,height:1080}});
const out='C:/Users/user/Documents/ChatGPT/임산부 AI/.ctg-appendix';
const C={blue:'#001CA0',ink:'#323232',muted:'#6B7280',pale:'#F1F4FC',amber:'#BF7226'};
const refs={nice:'https://www.nice.org.uk/guidance/ng229/chapter/Recommendations',ctu:'https://people.ciirc.cvut.cz/~spilkjir/data.html',ajou22:'https://doi.org/10.3349/ymj.2022.63.7.692',ajou25:'https://doi.org/10.1038/s41598-025-02849-4',deep:'https://doi.org/10.3389/fped.2023.1190441'};
function text(s,t,x,y,w,h,size=36,color=C.ink,bold=false,align='left',url){
 const sh=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0},...(url?{hyperlink:{uri:url,isExternal:true}}:{})});
 sh.text=t;sh.text.style={fontSize:size,typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',color,alignment:align,verticalAlignment:'middle'};sh.text.insets=0;return sh;
}
function slide(title,n,foot){
 const s=p.slides.add();s.background.fill='#FFFFFF';
 s.shapes.add({geometry:'rect',position:{left:0,top:0,width:1920,height:21},fill:C.blue,line:{fill:'none',width:0}});
 text(s,title,90,46,1740,110,62,C.blue,true,'center');
 text(s,`의료진 협의 ${n} / 6`,1635,1020,210,35,22,C.muted,false,'right');
 text(s,foot,110,967,1500,68,23,C.muted);
 return s;
}
function table(s,values,widths,top=230,height=570,size=33){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:110,top,width:1700,height,values,columnWidths:widths});
 t.borders.assign({fill:'#D9DFEF',width:1,style:'solid'});
 for(let r=0;r<values.length;r++){t.rows[r].height=height/values.length;for(let c=0;c<values[0].length;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.blue:(r%2?C.pale:'#FFFFFF');cell.text.style={fontSize:size,typeface:r===0?'Gmarket Sans Bold':'Gmarket Sans Medium',color:r===0?'#FFFFFF':C.ink};}}
 t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({margins:{left:20,right:18,top:12,bottom:12},anchor:'center'});return t;
}
function emphasis(s,t,y=855,size=40){text(s,t,110,y,1700,95,size,C.blue,true);}
function notes(s,t,keys){s.speakerNotes.text=t+'\n\n확인 출처 (2026.11.11 열람):\n'+keys.map(k=>refs[k]).join('\n');}

let s=slide('NICE의 10분과 AI 입력 길이의 의미',1,'근거: NICE NG229 §1.4 — 분만 중 CTG 지침 · 2026.11.11 확인');
table(s,[['평가 항목','NICE가 사용하는 시간','우리 연구에서 확인할 점'],['기저 태아심박수','안정된 10분에서 가속·감속을 제외해 평가','기저선 계산에 필요한 맥락'],['자궁수축 빈도','10분 동안의 수축 횟수','수축 특징을 계산하는 구간'],['변이도','1분 구간에서 측정하며,\n저하 지속 시간은 30~50분 등으로 구분','특징마다 필요한 관찰 시간이 다름'],['전체 CTG 판단','이전 기록의 변화와 임상 상황을 함께 검토','모델 입력 길이·갱신 간격은 별도 설계']],[350,690,660],235,565,34);
emphasis(s,'10분은 임상 평가의 중요한 단위이며, AI 입력 길이는 별도로 합의해야 합니다.',845,38);
notes(s,'NICE NG229의 10분은 기저 심박수와 자궁수축 평가에 쓰입니다. 모든 AI 입력이나 전체 CTG 판독을 10분으로 고정한다는 뜻은 아닙니다. 변이도는 1분 구간에서 측정하고, 저하 지속 시간에는 더 긴 기준을 적용합니다. 분만 중 지침이므로 재택·산전 적용은 별도 검토가 필요합니다. 질문: 우리 대상에서 최소한 얼마의 파형과 이전 맥락이 필요한가요?', ['nice']);

s=slide('유사 CTG 연구의 시간 단위와 정답',2,'[1] CTU-UHB 판독 자료  [2] Park 2022  [3] Park 2025  [4] Ben M’Barek 2023 · 링크는 발표자 노트');
table(s,[['연구·자료','사용한 시간','예측·분류의 정답'],['[1] CTU-UHB 전문의 판독','Step 1·2: 각 30분\nStep 3: 분만 2기 전체','FIGO 정상 / 의심 / 병적\n모델 학습에 이용하는 판독 자료'],['[2] 아주대 연구 (2022)','24분 기록 선택 → 20분 입력','전문의 정상 / 비정상'],['[3] 아주대 참여 다기관 연구 (2025)','5분 구간으로 분할·라벨링','전문의 정상 / 비정상'],['[4] DeepCTG 1.0 (2023)','기본 30분 입력\n10~75분 길이 비교','출생 후 제대동맥 pH 기반\n산증 위험 예측']],[580,550,570],220,620,32);
emphasis(s,'5분·10분·20분·30분을 비교할 때, “무엇을 맞히는가”도 같아야 합니다.',865,38);
notes(s,'CTU-UHB 행은 예측 모델 논문이 아니라 현재 학습에 쓰는 전문의 판독 자료입니다. 2022년 아주대 연구는 24분 기록을 선택한 뒤 앞뒤 잡음을 줄이기 위해 20분으로 잘랐습니다. 2025년 다기관 연구는 5분 단위 정상/비정상 판독을 사용했습니다. 이는 아주대 전체 현재 진료 운영을 뜻하지 않습니다. DeepCTG 1.0은 주 분석에 마지막 가용 30분을 사용하고 10,20,30,40,50,60,75분을 비교했습니다. 정답은 전문의 상태 라벨이 아니라 출생 pH입니다. 서로 다른 TASK의 성능 수치를 직접 우열 비교하지 않습니다.', ['ctu','ajou22','ajou25','deep']);

s=slide('의료진은 몇 명이 어떻게 판독했나?',3,'판독 인원은 저자 수와 다름 · 전체 참여 인원과 기록 1건당 판독 인원을 구분');
table(s,[['연구·자료','판독 의료진 구성','기록별 판독·의견 조정'],['CTU-UHB 판독 자료','전문의 패널 9명','판독 불가·반복 판독 존재\n기록·STEP별 유효 판독 수 확인'],['아주대 연구 (2022)','초기 판독 3명 + 선임 2명\n구성상 총 5명','각 기록은 초기 1명 + 선임 2명 검토\n의견 차이는 선임과 협의'],['다기관 연구 (2025)','병원별 독립 판독 2명\n불일치 시 선임 1명 추가','기록당 2명, 불일치 시 3명\n전체 고유 판독자 수는 본문 미명시'],['DeepCTG 1.0 (2023)','비교 대상: CTU-UHB 전문의 9명','기존 9명 판독을 비교에 활용\n학습 정답은 pH: 신규 9명 라벨링 아님']],[440,590,670],220,630,32);
emphasis(s,'우리도 판독 인원뿐 아니라 독립 판독·불일치 해결 원칙을 정해야 합니다.',867,38);
notes(s,'2022년 논문은 초기 판독자 3명에게 자료를 나누고, 각 기록을 선임 2명이 함께 재검토한 절차를 기술합니다. 구성상 총 5명이며 모든 기록을 5명이 독립 판독한 것은 아닙니다. 2025년 연구는 병원별 2명 독립 판독 후 불일치 시 15년 이상 경력 선임이 결정합니다. 병원 수를 곱해 전체 고유 인원을 추정하지 않았습니다. CTU-UHB는 패널 9명이지만 반복 판독과 판독불가를 고려해야 합니다. DeepCTG의 9명은 기존 CTU 판독과의 비교입니다.', ['ctu','ajou22','ajou25','deep']);

s=slide('CTU-UHB: STEP와 정답 구간을 맞춰야 합니다',4,'근거: CTU-UHB 공식 전문의 판독 설명 · eval_step1~3와 eval_step4는 서로 다른 평가');
table(s,[['STEP','의료진에게 제시한 구간','평가 내용'],['1','분만 1기 종료 최대 60분 전부터\n30분 구간','정상 / 의심 / 병적'],['2','분만 1기 종료 최대 30분 전부터\n30분 구간','정상 / 의심 / 병적'],['3','분만 2기 전체\n신호가 5분 이상 있을 때 제시','정상 / 의심 / 병적'],['4','분만 결과에 대한 예측 평가','제대동맥 pH 관련 저산소증 범주']],[230,900,570],220,610,33);
text(s,'Step 3까지 모두 “30분 간격”으로 간주하면 입력과 정답이 어긋날 수 있습니다.',110,855,1700,65,35,C.amber,true);
text(s,'우리 30분 입력은 어느 STEP의 판독과 대응시킬지 확인이 필요합니다.',110,923,1700,55,36,C.blue,true);
notes(s,'공식 설명상 Step 1과 2는 분만 1기의 연속된 30분 창이며, Step 3은 5분 이상 확보된 분만 2기 전체입니다. Step 4는 결과 예측입니다. 현재 사용 CSV의 어느 STEP를 정답으로 삼았는지, 실제 잘라낸 30분과 시간적으로 일치하는지 먼저 확인해야 합니다. 재판독 설계에서는 판독자에게 보여주는 파형과 임상 정보의 범위를 고정해야 합니다.', ['ctu']);

s=slide('의료진께 드리고 싶은 핵심 질문',5,'협의 요청: 아래 항목을 확정한 뒤 데이터 라벨링과 비교 실험을 진행하고자 합니다');
table(s,[['결정 항목','의료진께 여쭙고 싶은 내용'],['TASK·사용 환경','태아 상태 확인 / 분만 임박 / 조산 위험 중 무엇이 우선인가요?\n만삭·고위험 산모, 산전·분만 중·재택 중 어느 범위부터 검증할까요?'],['입력 시간·갱신 간격','5분 / 10분 / 30분 중 필요한 관찰 길이는 얼마인가요?\n입력 길이와 결과를 갱신하는 간격을 따로 정할까요?'],['정답·분류 기준','NICE / FIGO / 병원 기준 중 무엇을 적용할까요?\n정상·의심·병적을 유지할까요, 의심과 병적을 합칠까요?'],['판독 인원·합의','몇 명이 독립 판독할 수 있나요?\n불일치·동률·판독불가·반복 판독은 어떻게 처리할까요?'],['알림·성공 기준','누구에게 어떤 상태가 얼마나 지속되면 알릴까요?\n놓침·오경보·검출 지연의 허용 기준은 어느 정도인가요?']],[360,1340],215,680,33);
notes(s,'기존 데이터 조건에 우리 목표를 자동으로 맞추기보다 의료진과 사용 목적을 먼저 정하고자 합니다. 현재 연구는 태아 상태 분류입니다. 분만 임박 또는 조산 예측을 우선한다면 예측할 사건과 시간 범위, 임상 결과 정답을 새로 정의해야 합니다. 입력 길이와 판독 간격을 구분하고, 의심 처리와 판독 불일치 규칙을 정하는 것이 이번 회의의 핵심입니다. 본 슬라이드는 확정 정책이 아닌 연구팀의 질문입니다.', []);

s=slide('우리 연구의 기준을 먼저 합의해야 합니다',6,'회의 산출물: 연구팀·의료진이 함께 확정한 판독·데이터·평가 기준서 1부');
text(s,'데이터가 다르면 정답도 달라집니다. 우리 TASK에 맞는 기준이 필요합니다.',110,185,1700,100,45,C.blue,true);
table(s,[['기준서에 남길 항목','논의용 초안 — 의료진 합의 후 확정'],['적용 대상·TASK','대상군·측정 환경·우선 임상 질문을 먼저 명시'],['시간·라벨 정렬','입력 길이 / 갱신 간격 / 라벨 시작·종료 시각을 각각 기록'],['판독 절차','예: 2명 독립 판독 + 불일치 시 제3자 조정\n참여 가능 인원과 판독 부담을 고려해 확정'],['평가·알림','산모 단위 분리 평가와 외부 검증\n미검출·오경보·지연 및 알림 대응 기준 합의']],[400,1300],330,495,34);
emphasis(s,'소규모 공동 판독 → 기준 차이 조정 → 기준서 확정 → 본 실험',862,40);
notes(s,'다기관 연구의 2명 독립 판독+조정자 방식은 참고 가능한 초안일 뿐 우리 연구의 확정 기준이 아닙니다. 먼저 예시 기록을 공동 검토하여 같은 시간 구간을 보고도 의견이 갈리는 지점을 정리하고, 판독 기준서를 확정한 다음 본격적인 라벨링과 평가를 진행하는 것을 제안합니다. 원시 3분류와 판독자별 의견을 보존하면 이후 2진 변환 규칙을 검토할 수 있습니다.', ['ajou25']);

await (await PresentationFile.exportPptx(p)).save(out+'/appendix.pptx');
for(let i=0;i<p.slides.items.length;i++){const png=await p.export({slide:p.slides.getItem(i),format:'png',scale:1});await fs.writeFile(out+`/appendix-${i+1}.png`,new Uint8Array(await png.arrayBuffer()));}
console.log(JSON.stringify({slides:p.slides.items.length,path:out+'/appendix.pptx'}));
