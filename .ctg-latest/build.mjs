import fs from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
const skill='C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1110.11258/skills/presentations';
process.env.RUNTIME_NODE_MODULES='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-778-0_26.1110.778.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const {importRuntimeModule}=await import(pathToFileURL(skill+'/container_tools/runtime_helpers.mjs').href);
const {Presentation,PresentationFile}=await importRuntimeModule('@oai/artifact-tool');
const p=Presentation.create({slideSize:{width:1920,height:1080}});
const root='C:/Users/user/Documents/ChatGPT/임산부 AI';
const blue='#001CA0',ink='#323232',grey='#596579',green='#167C70';
function txt(s,t,x,y,w,h,z=36,c=ink,b=false,url){let a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0},...(url?{hyperlink:{uri:url,isExternal:true}}:{})});a.text=t;a.text.style={typeface:b?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:z,color:c,bold:b,verticalAlignment:'middle'};a.text.insets=0;return a;}
function slide(title,foot,url){const s=p.slides.add();s.background.fill='#FFFFFF';s.shapes.add({geometry:'rect',position:{left:0,top:0,width:1920,height:21},fill:blue,line:{fill:'none',width:0}});txt(s,title,110,46,1700,100,54,blue,true);txt(s,foot,110,962,1700,60,24,grey,false,url);return s;}
async function paper(title,file,journal,rows,conclusion,foot,url){const s=slide(title,foot,url);const b=await fs.readFile(file);s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',position:{left:110,top:175,width:660,height:750},fit:'contain',alt:'논문 원문 첫 페이지'});txt(s,journal,850,175,950,65,36,blue,true);for(let i=0;i<rows.length;i++){txt(s,rows[i][0],850,275+i*145,940,40,30,grey,true);txt(s,rows[i][1],850,320+i*145,940,85,36);}txt(s,conclusion,850,855,940,85,34,green,true);return s;}
function table(s,v,widths,top=220,height=600,size=32){const t=s.tables.add({rows:v.length,columns:v[0].length,left:110,top,width:1700,height,values:v,columnWidths:widths});t.borders.assign({fill:'#D5DCE9',width:1,style:'solid'});for(let r=0;r<v.length;r++){t.rows[r].height=height/v.length;for(let c=0;c<v[0].length;c++){const a=t.getCell(r,c);a.fill=r===0?blue:r%2?'#F0F3F9':'#FFFFFF';a.text.style={fontSize:size,typeface:r===0?'Gmarket Sans Bold':'Gmarket Sans Medium',color:r===0?'#FFFFFF':ink};}}t.cells.block({row:0,column:0,rowCount:v.length,columnCount:v[0].length}).assign({margins:{left:18,right:18,top:12,bottom:12},anchor:'center'});return t;}
await paper('국내 다기관 연구: 5분 CTG의 정상·비정상 분류',root+'/ctg_ml/reports/paper_5min_review_20261108/paper_first_page.png','Park 등, Scientific Reports (2025)',[['자료와 목표','14개 병원, 22,522건의 분만 기록\n5분 CTG를 정상 / 비정상으로 분류'],['판독 의료진','병원별 2명 독립 판독\n의견이 다르면 선임 전문의 1명이 결정'],['주요 결과','내부 AUROC 0.880\n외부 3개 병원 0.862 / 0.895 / 0.862'],['우리 연구에 주는 의미','5분별 정답과 외부 검증의 참고 사례\n현재 CTU Step별 정답과는 구분']], '실시간 알림의 임상 효과는 후속 검증 과제', '출처: Park et al. 2025, Scientific Reports 15:19617 · doi:10.1038/s41598-025-02849-4','https://doi.org/10.1038/s41598-025-02849-4');
await paper('DeepCTG: 30분 파형으로 출생 시 산증 위험 예측',root+'/.ctg-latest/deep2023.png','Ben M’Barek 등, Frontiers in Pediatrics (2023)',[['입력과 예측 대상','기본 입력 30분, 10~75분 길이 비교\n주 분석 정답: 출생 시 제대동맥 pH < 7.05'],['의료진 평가의 역할','CTU-UHB의 기존 전문의 9명 판독과 비교\n학습 정답은 전문의 판독 등급이 아닌 pH'],['시간 길이 비교 결과','10분 AUC 0.679, 30분 0.760\n60분 0.779, 75분 0.788 (논문 Table 9)'],['우리 연구에 주는 의미','입력 길이에 따라 성능이 달라짐\n판독 재현과 출생 결과 예측을 구분']], '30분을 그대로 채택하기보다 우리 목표로 검증', '출처: Ben M’Barek et al. 2023 · doi:10.3389/fped.2023.1190441 · Table 9','https://doi.org/10.3389/fped.2023.1190441');
let s=slide('연구마다 입력 시간과 정답, 판독 절차가 다릅니다','근거: Park 2022 (YMJ), Park 2025 (Scientific Reports), DeepCTG 2023, CTU-UHB 판독 설명');
table(s,[['연구·자료','시간과 정답','판독 의료진과 평가 절차'],['아주대 연구 (2022)','24분 선택 후 20분 입력\n정상 / 비정상','총 5명 구성: 초기 3명 + 선임 2명\n각 기록: 초기 1명, 선임 2명 재검토'],['다기관 연구 (2025)','5분 입력\n정상 / 비정상','병원별 2명 독립 판독, 불일치 시 1명 추가\n전체 고유 판독자 수는 본문 미명시'],['DeepCTG (2023)','기본 30분, 10~75분 비교\n출생 시 pH 기반 결과','기존 CTU 전문의 9명과 비교\n새로 9명이 학습 라벨을 만든 연구는 아님'],['현재 CTU-UHB 연구','Step 1·2 각 30분, Step 3 분만 2기\n정상 / 의심 / 병적','전문의 패널 9명\n기록·Step별 유효 판독 수는 다를 수 있음']],[420,620,660],210,610,30);
txt(s,'전체 참여 인원과 기록 1건당 판독 인원을 구분해야 합니다.',110,850,1700,70,39,blue,true);
// Sources remain on-slide because the user requested no speaker notes.
txt(s,'2022 논문',110,920,260,35,22,grey,false,'https://doi.org/10.3349/ymj.2022.63.7.692');txt(s,'2025 논문',400,920,260,35,22,grey,false,'https://doi.org/10.1038/s41598-025-02849-4');txt(s,'DeepCTG',690,920,260,35,22,grey,false,'https://doi.org/10.3389/fped.2023.1190441');txt(s,'CTU 판독 설명',980,920,350,35,22,grey,false,'https://people.ciirc.cvut.cz/~spilkjir/data.html');
s=slide('NICE의 10분과 AI가 관찰하는 시간','출처: NICE NG229 §1.4 (분만 중 CTG) · 우리 연구의 입력·갱신 간격은 의료진 협의 후 결정','https://www.nice.org.uk/guidance/ng229/chapter/Recommendations');
table(s,[['구분','의미','우리 연구에서 정할 내용'],['NICE의 10분','기저 태아심박수와 자궁수축 빈도를\n평가할 때 사용하는 시간 단위','소견마다 필요한 관찰 시간이 다름\nAI 입력 길이는 별도 결정'],['AI 입력 길이','한 번 판단할 때 보는 파형의 길이','5분 / 10분 / 20분 / 30분 등 비교\n이전 파형을 얼마나 함께 볼지 결정'],['결과 갱신 간격','새로운 결과를 다시 내는 주기','입력 길이와 별도로 결정\n예: 최근 10분을 보고 1분마다 갱신 (협의안)'],['예측 시점','현재 상태를 분류하는지,\n앞으로 생길 사건을 예측하는지','현재 판독 / 향후 위험 발생 / 분만 임박\n미래 예측이면 몇 분·몇 시간 앞인지 정의']],[340,690,670],220,600,33);
txt(s,'임상적으로 필요한 맥락을 먼저 정하고, 시간 길이별 성능을 비교하겠습니다.',110,855,1700,80,38,blue,true);
s=slide('의료진께 질문 1: 우선 목표와 적용 대상을 정하고 싶습니다','협의안: 현재 결과는 CTU의 전문가 판독 재현 성능입니다. 분만 임박·조산 예측 성능은 검증하지 않았습니다.');
table(s,[['선택할 목표','AI가 답할 질문','필요한 정답'],['현재 태아 상태 판독','지금 의료진이 확인해야 할\nCTG 소견이 있는가?','해당 구간의 전문의 판독\n정상 / 의심 / 병적 또는 정상 / 확인 필요'],['태아 위험의 조기 예측','앞으로 정해진 시간 안에\n위험 상태가 발생하는가?','위험의 정의와 발생 시각\n예측 시점 이후 결과'],['분만 임박·조산 위험','언제 출산할 가능성이 높은가?\n조산 가능성이 높은가?','분만 시각, 임신 주수 등\n판독 등급과 별도의 목표 변수']],[430,620,650],215,520,33);
txt(s,'우선 검증 대상은 만삭 / 고위험 / 조산 위험 산모 중 누구인가요?',110,780,1700,70,37,blue,true);
txt(s,'사용 환경은 산전 외래 / 분만실 / 재택 중 어디부터 시작할까요?',110,865,1700,70,37,blue,true);
s=slide('의료진께 질문 2: 정답과 알림 기준을 함께 정하고 싶습니다','합의가 필요한 항목입니다. 시간·인원은 의료진 협의 후 확정합니다.');
table(s,[['결정 항목','의료진께 여쭙고 싶은 내용'],['관찰 시간','5·10·20·30분 중 최소 얼마의 파형이 필요한가요?\n현재 구간 외에 이전 기록과 임상정보를 얼마나 보여드릴까요?'],['분류 기준','NICE / FIGO / 병원 기준 중 무엇을 적용할까요?\n3분류를 유지할까요, 정상 / 확인 필요로 구분할까요?'],['판독 인원과 합의','몇 명의 독립 판독이 가능할까요?\n의견 차이·동률·판독 불가·반복 판독은 어떻게 처리할까요?'],['알림과 성공 기준','누구에게, 어떤 상태가 얼마나 지속되면 알릴까요?\n놓침·시간당 오경보·검출 지연의 허용 범위는 얼마인가요?']],[360,1340],210,645,35);
txt(s,'정확도뿐 아니라 “위험을 놓친 정도”와 “불필요한 경고”를 함께 평가하겠습니다.',110,877,1700,70,36,blue,true);
s=slide('우리 연구의 기준을 먼저 확정할 필요가 있습니다','제안하는 진행 순서: 일부 사례 공동 검토 → 판독·평가 기준 문서화 → 기준 고정 후 비교 실험');
txt(s,'논문의 시간 길이와 판독 기준을 그대로 섞으면\n모델이 무엇을 맞혀야 하는지 달라질 수 있습니다.',110,190,1700,130,46,blue,true);
table(s,[['합의 문서에 남길 항목','구체적으로 정할 내용'],['대상과 목표','산모·진료 환경, 현재 판독인지 미래 위험 예측인지'],['파형과 정답','입력 길이, 갱신 간격, 적용 지침의 버전, 2·3분류 정의'],['판독 절차','판독자 수, 독립 판독, 의견 차이 조정, 신호 불량 처리'],['검증과 알림','환자별 자료 분리, 외부 검증, 놓침·오경보·지연 기준']],[460,1240],360,475,35);
txt(s,'먼저 의료진과 기준에 합의한 뒤, 그 기준에 맞춰 연구를 진행하겠습니다.',110,870,1700,75,40,green,true);
await(await PresentationFile.exportPptx(p)).save(root+'/.ctg-latest/additions.pptx');
console.log(JSON.stringify({slides:p.slides.items.length}));

