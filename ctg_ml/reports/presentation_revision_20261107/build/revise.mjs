import fs from 'node:fs/promises';
import path from 'node:path';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const source=(await fs.readFile('source-path.txt','utf8')).trim();
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const original=(await fs.readFile('inspect.ndjson','utf8')).trim().split('\n').map(JSON.parse);
const root=path.resolve('../../..');
const NICE='https://www.nice.org.uk/guidance/ng229/chapter/recommendations';
const DATA='https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/';
const EXP='https://people.ciirc.cvut.cz/~spilkjir/data.html';
const FIGO='https://obgyn.onlinelibrary.wiley.com/doi/10.1016/j.ijgo.2015.06.020';
const blue='#001CA0',grey='#525F73';
function txt(s,text,x,y,w,h,size=36,color='#323232',bold=false){
 const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=text;a.text.style={typeface:bold?'Gmarket Sans Bold':'Gmarket Sans Medium',fontSize:size,color,bold,verticalAlignment:'middle'};a.text.insets=0;return a;
}
function reset(n,title){
 const s=p.slides.items[n-1];const info=original[n-1];
 const titleId=info.elements.find(e=>e.kind==='textbox'&&e.position.top===46)?.id;
 const footerId=info.elements.find(e=>e.text===`${String(n).padStart(2,'0')} / 22`)?.id;
 for(const e of info.elements){
  if(e.id===titleId||e.id===footerId||(e.kind==='image'&&e.position.height<30))continue;
  const c=e.kind==='image'?s.images:e.kind==='table'?s.tables:e.kind==='chart'?s.charts:s.shapes;
  c.deleteById(p.resolve(e.id).id);
 }
 const titleObj=p.resolve(titleId);titleObj.text=title;titleObj.text.style={typeface:'Gmarket Sans Bold',fontSize:60,color:blue,alignment:'center'};
 s.speakerNotes.text='';return s;
}
function table(s,rows,{y=250,h=570,widths=null,size=34}={}){
 const tb=s.tables.add({rows:rows.length,columns:rows[0].length,left:110,top:y,width:1700,height:h,values:rows,...(widths?{columnWidths:widths}:{})});
 for(let r=0;r<rows.length;r++)for(let c=0;c<rows[r].length;c++){
  const cell=tb.getCell(r,c);cell.fill=r===0?blue:r%2?'#F0F3FA':'#FFFFFF';
  cell.text.style={typeface:'Gmarket Sans Medium',fontSize:r===0?size:size-1,color:r===0?'#FFFFFF':'#323232',bold:r===0};
 }
 return tb;
}
function note(s,text){txt(s,text,110,945,1690,65,27,grey);}
function takeaway(s,text){txt(s,text,110,850,1700,70,37,blue,true);}
function notes(s,text){s.speakerNotes.text=text;}
async function pic(s,rel,x,y,w,h){const b=await fs.readFile(path.join(root,rel));s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',position:{left:x,top:y,width:w,height:h},fit:'contain',alt:rel});}
// Original cover, typography and branding remain in place.
p.resolve(original[0].elements.find(e=>e.text==='CTG 기반').id).text='CTG 데이터 판독';
p.resolve(original[0].elements.find(e=>e.text==='태아 상태 분류 연구').id).text='분석 방법과 AI 연구 현황';
const subtitle=p.resolve(original[0].elements.find(e=>e.text?.startsWith('데이터 ·')).id);
subtitle.text='판독 기준과 실제 파형 사례\nCTU-UHB 분석 결과 및 후속 검증';subtitle.position={left:480,top:700,width:960,height:110};
notes(p.slides.items[0],'연구 진행상황 업데이트: 2026-11-07. 임상 판독 교육용 기준과 모델 실험의 평가 기준을 구분한다.');
let s=reset(2,'연구 범위와 현재 확인한 결과');
table(s,[['구분','현재 확인한 내용'],['임상 판독 이해','기저선, 변동성, 감속, 자궁수축을 함께 평가'],['데이터 구성','CTU-UHB 552개 기록과 별도 전문가 판독 파일'],['기준 모델','Step 2의 468건으로 정상·의심·병적 3분류'],['평가 결과','36개 특징 모델 정확도 73.23%\n10회 반복 5분할 내부 평가 평균'],['현재 한계','병적 누락과 오탐을 함께 안정적으로 줄인 방법은 미확인']],{widths:[380,1320],size:35});
takeaway(s,'목표는 전체 정확도와 함께 병적 누락·오탐을 줄이는 것');
note(s,'초기 이진분류 80.77%와 최근 3분류 73.23%는 과제가 달라 직접 비교할 수 없음');
notes(s,'근거: ctg_ml/runs/uc_missing_20261104/summary.json. baseline36 10회 평균. 초기 이진분류 수치는 첨부 원본 8~9쪽의 역사적 결과이며 이번 3분류 결과와 구분.');
s=reset(3,'CTU-UHB가 제공하는 정보');
table(s,[['자료','포함 내용','분석에서의 역할'],['원본 파형','FHR와 UC, 각 4 Hz\n552개 분만 중 기록','신호 품질 평가와 특징 추출'],['임상정보','산모 나이, 임신·출산 횟수\n임신 주수, 분만 관련 정보','항목별 결측과 사용 가능 시점 확인'],['출생 결과','제대동맥 pH, 혈액가스\nApgar, 체중, 신생아 상태','별도 결과 예측·검증 목표'],['별도 전문가 파일','9명 판독자의 Step별 등급\n정상·의심·병적·판독불가','현재 분류 모델의 평가 기준']],{widths:[310,700,690],size:34});
takeaway(s,'임상정보는 .hea 헤더에 있고, 전문가 등급은 별도 CSV로 제공');
note(s,'모든 항목이 모든 기록에서 완전한 것은 아님. 감속별 판독 근거 주석은 현재 자료에 없음');
notes(s,`${DATA}\n${EXP}\nPhysioNet 원본 설명과 별도 공개 전문가 주석의 배포 위치를 구분. 출생 후 알게 되는 정보는 분만 중 예측 입력에 넣지 않는다.`);
s=reset(4,'현재 모델의 정답과 임상 결과의 차이');
table(s,[['항목','현재 연구의 처리'],['예측 대상','전문가의 정상·의심·병적 판독 등급'],['정답 집계','유효 전문가 5명 이상, 3분류 최다득표\n동률 기록 제외, 반복 판독은 전문가별 첫 판독 사용'],['기준 집단','Step 2 총 468건\n정상 190건, 의심 216건, 병적 62건'],['보존할 정보','대표 등급과 함께 전문가별 투표 분포 보존'],['구분할 결과','병적 CTG 판독은 출생 후 산증·손상 확진과 다름']],{widths:[360,1340],size:35});
takeaway(s,'판독 모방과 출생 결과 예측은 서로 다른 연구 질문');
note(s,'이진분류를 할 때는 의심+병적 표를 먼저 합산한 뒤 다수결. 3분류 최다득표 후 통합과 다름');
notes(s,`${EXP}\n로컬 기준 데이터: ctg_ml/artifacts/step2_plurality/dataset.npz. 3분류 최다득표는 과반수 동의와 같지 않음.`);
s=reset(5,'전체 기록과 Step별 판독 구간');
table(s,[['구간','전문가에게 제시한 범위','최근 분석 대상'],['Step 1','분만 1기 종료 전 약 60~30분','513개 구간'],['Step 2','분만 1기 종료 전 마지막 30분','468개 구간'],['Step 3','분만 2기 전체\n5분 이상 기록이 있을 때 평가','287개 구간'],['Step 4','출생 후 제대동맥 pH 수준 예측','CTG 3분류 학습에서 제외']],{widths:[290,960,450],size:35});
takeaway(s,'전체 구간 실험: 549개 기록에서 1,268개 구간');
note(s,'Step은 병의 진행 단계가 아님. 짧아서 없는 구간은 정상으로 채우지 않고 평가 대상에서 구분');
notes(s,`${EXP}\nctg_ml/runs/all_steps_20261107/dataset_summary.json 및 protocol.json. 같은 기록의 모든 구간은 동일 fold에 둔다. 구간 라벨은 이상 발생 시각 라벨이 아님.`);
s=reset(6,'의료진이 확인하는 CTG 판독 요소');
table(s,[['요소','무엇을 보는가','해석 시 주의점'],['기저선','안정된 구간의 기본 심박수\n일반적 정상 범위 110~160 bpm','순간값이나 전체 중앙값과 구분'],['변동성','기저선 주변의 작은 오르내림\n일반적 정상 범위 5~25 bpm','큰 감속을 좋은 변동성으로 세지 않음'],['감속','심박수 감소의 깊이·지속시간\n회복 양상과 반복성','UC와 시작·최저점·회복 시점 비교'],['자궁수축','수축 빈도와 쉬는 간격','외부 UC 높이를 절대 압력으로 해석하지 않음']],{widths:[280,760,660],size:34});
takeaway(s,'심박수가 110~160 안에 있다는 이유만으로 정상은 아님');
note(s,'분만 중 판독 설명용. 가속, 이전 기록 변화, 임상 위험요인도 함께 고려');
notes(s,`${NICE}\n${FIGO}\n기저선과 변동성 정의는 지침에 따른 구간 판독을 필요로 한다. 로컬 잔차 변동성 proxy를 임상 변동성과 동일시하지 않는다.`);
s=reset(7,'정상·의심·병적을 정하는 방식');
txt(s,'현재 NICE 분만 중 CTG 기준의 구조',110,185,1700,60,39,blue,true);
table(s,[['최종 분류','각 항목 평가를 합치는 방법'],['정상','기저선·변동성·감속·수축에서 주의 또는 위험 항목 없음'],['의심','주의 항목 1개, 위험 항목 없음'],['병적','위험 항목 1개 이상 또는 주의 항목 2개 이상']],{y:285,h:430,widths:[320,1380],size:38});
txt(s,'예: 실제 후기 감속은 현재 NICE에서 위험 항목으로 분류\n조기 감속만 있고 나머지가 정상이라면 정상일 수 있음',110,750,1700,130,36,blue,true);
note(s,'CTU의 과거 FIGO 기반 전문가 라벨과 현재 NICE 기준을 동일시하지 않음');
notes(s,`${NICE}\nNICE NG229 1.4.24, 1.4.29, 1.4.32. 2025년 변경: 후기 감속은 지속시간·반복성에 관계없이 red feature. 병적 등급은 신생아 손상 확진이 아니다. 과거 CTU 라벨은 당시 FIGO 기반 평가.`);
s=reset(8,'자궁수축과 태아 심박수의 시간 관계');
await pic(s,'reports/uc_fhr_explanation_20261107/uc_fhr_timing.png',100,180,1720,790);
note(s,'설명용 합성 파형. UC가 상승할 때 FHR도 함께 상승해야 하는 것은 아님');
notes(s,`${NICE}\n${FIGO}\n세 그림은 정상·의심·병적의 일대일 분류표가 아니다. 후기 감속은 수축 정점 이후 최저점, 수축 종료 이후 회복을 보이며 전체 파형에서 확인해야 한다.`);
s=reset(9,'UC 결측과 신호 품질의 처리');
table(s,[['확인 항목','현재 관찰 또는 처리 원칙'],['UC 품질 의심','468건 중 129건에서 5분 이상 동일값 유지\n이 중 4건은 입력 30분 전체가 일정한 값'],['해석 제한','장시간 0 또는 일정값을 수축 없음으로 단정하지 않음'],['결측 처리 실험','5분 이상 동일값 구간의 UC 마스크를 0으로 설정\nFHR 특징은 유지하고 UC 관련 13개 특징 재계산'],['보존 원칙','시간축을 유지하고 긴 결측을 임의로 연결하지 않음'],['분석 방법','품질 집단별 오류율과 동일 기록의 예측 변화를 함께 비교']],{widths:[370,1330],size:34});
takeaway(s,'129건은 품질 의심 기준에 해당하며 센서 고장 확정 건수가 아님');
note(s,'기존 오류율: 품질 의심 129건 27.13%, 나머지 339건 26.64%. 뚜렷한 집중은 확인되지 않음');
notes(s,'ctg_ml/reports/uc_quality_count_20261104/record_audit.csv; ctg_ml/runs/uc_missing_20261104/summary.json. 반복 10회 평균 오류율이며 집단별 클래스 분포가 다름.');
s=reset(10,'기준 모델과 평가 방법');
table(s,[['항목','설정과 확인 사항'],['입력','Step 2 FHR·UC 30분과 유효 신호 마스크'],['기준 모델','36개 특징의 TabICL\nFHR 관련 23개, UC 관련 13개 특징'],['기록 단위 분할','5분할을 서로 다른 시드로 반복\n동일 기록의 모든 구간을 같은 분할에 배정'],['주요 지표','3분류 정확도와 Macro-F1\n병적 누락(FN), 병적 오탐(FP), 새로 발생한 누락'],['누출 방지','테스트 기록은 학습·사전학습·튜닝에서 제외']],{widths:[370,1330],size:34});
takeaway(s,'평균 누락 수가 줄어도, 기존에 맞혔던 병적을 새로 놓치는지 확인');
note(s,'현재 수치는 내부 반복 평가. 반복된 기록의 출현 횟수를 새로운 환자 수로 합산하지 않음');
notes(s,'ctg_ml/runs/uc_missing_20261104/protocol.json; ctg_ml/runs/all_steps_20261107/protocol.json. TabICL 문맥 학습과 신경망 가중치 미세조정을 구분한다. 실험을 반복한 데이터는 독립 최종 검증세트가 아니다.');
// Keep six case layouts, original waveforms and verified vote labels.
const captions={11:'검토 초점: 기저선과 작은 변동, 감속 여부. 정상 8표의 구체적 판독 근거는 미제공',12:'검토 초점: 안정된 심박수 범위만으로 정상 판정 불가. 변동성과 지속시간을 확대 확인',13:'검토 초점: 반복되는 깊은 감속과 회복 양상. UC가 없는 부분은 시간 관계 평가 제한',14:'검토 초점: 낮은 심박수 수준과 신호 품질. 상향 분류의 근거는 별도 분석 필요',15:'병적 5표·의심 4표로 의견이 갈린 기록. 아래 확대 구간의 감속 유형은 전문가 확정 주석 없음',16:'정상 4표·의심 3표·병적 2표. 최다득표 정상과 이진 다수결 확인필요가 달라지는 예'};
for(let n=11;n<=16;n++){
 const sl=p.slides.items[n-1];const foot=original[n-1].elements.find(e=>e.kind==='textbox'&&e.position.top===985);
 const ob=p.resolve(foot.id);ob.text=captions[n];ob.text.style={typeface:'Gmarket Sans Medium',fontSize:27,color:blue};
 notes(sl,`출처: 제공 PPT 원본의 CTU 사례와 로컬 기존 36개 특징 모델. Step 2, seed 101의 5-fold OOF 예시. 정답은 전문가 최다득표이며 임상 확진이 아님. 판독자의 실제 판단 근거 및 모델 인과적 설명을 제공하는 자료는 아님. ${EXP}`);
}
// Show actual delayed timing instead of duplicating an unannotated full trace.
const sl15=p.slides.items[14];const im15=p.resolve(original[14].elements.find(e=>e.kind==='image'&&e.position.height>30).id);
sl15.images.deleteById(im15.id);
await pic(sl15,'reports/uc_fhr_explanation_20261107/ctu1109_delayed_timing.png',210,275,1500,690);
notes(sl15,`CTU 1109 원본 56.5~59.2분. UC 정점 57.1292분, FHR 최저점 58.0292분, 차이 54초, 최저 118 bpm. 실제 후기 감속 확정이 아닌 지연 시간 관계 후보 예시. 원본 파형 보간·평활화 없음. ${FIGO}`);
s=reset(17,'UC 결측 처리 후 성능 비교');
txt(s,'동일 Step 2 468건, 10회 반복 5분할 평균',110,190,1700,60,36,blue,true);
table(s,[['방법','정확도','병적 누락','병적 오탐'],['기존 36개 특징','73.23%','33.0건','17.9건'],['UC 결측 처리','73.46%','32.7건','17.1건']],{y:300,h:360,widths:[650,350,350,350],size:38});
txt(s,'평균은 소폭 개선했지만, 기존에 맞혔던 병적의 추가 누락은 회당 1.0건\n새롭게 찾은 병적은 회당 1.3건으로 기록별 교환이 발생',110,715,1700,120,35);
takeaway(s,'평균 개선만으로 안전성이 개선됐다고 결론 내릴 수 없음');
note(s,'누락: 병적 62건 중 비병적으로 예측. 오탐: 정상·의심 406건 중 병적으로 예측. 소수점은 반복 평균');
notes(s,'ctg_ml/runs/uc_missing_20261104/summary.json 및 comparison.csv. 추가 누락 없는 안정적 개선은 미확인.');
s=reset(18,'전체 Step 학습의 결과와 한계');
txt(s,'동일 1,268개 구간, 3회 반복 5분할 평균',110,190,1700,60,36,blue,true);
table(s,[['학습 방법','정확도','병적 누락','병적 오탐'],['Step 2만 학습한 36개 모델','72.61%','72.3건','64.7건'],['전체 Step 학습, 36개 특징','74.21%','81.3건','37.0건'],['전체 Step 학습, 38개 특징','73.97%','81.0건','34.0건']],{y:295,h:430,widths:[710,330,330,330],size:35});
takeaway(s,'오탐은 감소했지만 병적 누락은 증가하여 기준 모델 교체 보류');
note(s,'병적 151개 구간, 비병적 1,117개 구간. 전체 기록을 실시간으로 누적 판독한 성능은 아님');
notes(s,'ctg_ml/runs/all_steps_20261107/comparison.csv 및 dataset_summary.json. 모든 방법을 동일 전체 구간에서 평가. 38개는 36개 특징에 구간 길이와 분만 2기 여부 추가. Step 2 전용 468건 성능과 분모가 다르다.');
s=reset(19,'추가 개선 실험에서 확인한 점');
table(s,[['검토한 방법','현재 결론'],['파형 직접 학습·사전학습','기준 36개 특징 대비 누락·오탐의 안정적 동시 개선 미확인'],['구간별 변화·감속 검출 개선','검출 오류와 품질 영향 점검 필요\n특징 추가만으로 개선을 보장하지 못함'],['전문가별 판독 학습·확률 결합','일부 분할의 개선이 다른 분할에서 유지되지 않음'],['UC 처리 모델과 50:50 결합','새 5개 분할에서 누락 33.2건에서 33.8건\n오탐 17.2건에서 16.4건']],{widths:[610,1090],size:34});
takeaway(s,'반복 분할에서 재현되는지 확인하고 새로 놓친 기록까지 비교');
note(s,'방법별 실험 집단·분할이 다르므로 서로 다른 표의 정확도를 단순 순위로 비교하지 않음');
notes(s,'정량 근거: ctg_ml/runs/uc_blend_followup_20261104/comparison.csv. 기타 방법은 기존 로컬 실험 보고서의 정성 요약이며 신규 성능 수치를 제시하지 않음.');
s=reset(20,'임상정보를 결합하는 후속 분석');
table(s,[['연구 질문','분석 설계'],['판독 예측에 임상정보가 도움이 되는가','FHR·UC만 사용한 모델과\n판독 시점에 알 수 있는 임상정보 추가 모델을 비교'],['병적 판독과 출생 결과가 얼마나 일치하는가','전문가 등급별 pH·Apgar 분포를 별도로 분석\n불일치 기록은 임상 검토 대상으로 제시'],['어떤 기록에서 반복해서 틀리는가','Step, 신호 품질, 판독 합의도별 오류율\n동일 기록의 누락·오탐 변화 추적'],['임상정보에 결측이 있는가','항목별 유효 수·결측률·시간적 가용성 점검']],{widths:[650,1050],size:34});
takeaway(s,'출생 후 pH·Apgar를 분만 중 예측 입력에 넣으면 정보 누출');
note(s,'이 슬라이드는 후속 분석 제안. 임상정보 결합의 성능 개선을 이미 입증한 것은 아님');
notes(s,`${DATA}\n임상정보 결합은 후속 실험 계획. 실제 입력은 해당 예측 시점까지 이용 가능한 항목만 사용. 분만 방식·출생 체중도 사용 시점과 목적을 검토.`);
s=reset(21,'다음 검증과 의료진 협의 항목');
table(s,[['우선순위','진행 내용','확인할 산출물'],['1. 구간 판독','기저선·변동성·감속의 위치와\nUC 품질을 의료진이 검토','이벤트별 근거 주석\n판독 불가 구간'],['2. 분석 기준 고정','입력 구간, 라벨 집계, 품질 기준\n선택·평가 분할을 사전 고정','누출 없는 재현 절차\n병적 누락 허용 기준'],['3. 임상정보 비교','시점상 가능한 정보만 결합\n클래스·품질 집단별 평가','누락·오탐 및 추가 누락\n불확실성 범위'],['4. 외부 검증','병원 기록의 독립 판독 수집\n장비·환경 차이를 별도 평가','외부 성능과 판독 일치도\n실시간 사용의 적합성']],{widths:[320,760,620],size:33});
takeaway(s,'현재 모델은 연구용 내부 평가 단계이며 외부 성능 검증이 필요');
note(s,'가정용·산전 환경은 분만 중 CTU와 사용 조건이 다르므로 별도 데이터에서 검증');
notes(s,'후속 연구 계획. 병원 파일에는 현재 정답 라벨이 없어 모델 성능의 확정 평가에 사용하지 않음.');
s=reset(22,'핵심 정리와 근거 자료');
txt(s,'CTG 판독은 FHR과 UC의 시간 관계 및 임상 상황을 함께 해석\n현재 모델은 전문가 3분류 판독을 예측하며 출생 결과와 구분\n정확도 외에 병적 누락·오탐·추가 누락을 함께 평가',110,225,1700,250,42,blue,true);
table(s,[['근거','자료'],['임상 판독','NICE NG229, FIGO CTG 가이드라인'],['데이터와 전문가 판독','PhysioNet CTU-UHB 및 Jiří Spilka 공개 주석'],['로컬 평가','UC 결측 처리 10회 반복, 후속 분할 5회\n전체 Step 3회 반복 평가 보고서']],{y:545,h:340,widths:[450,1250],size:31});
note(s,'자료 확인 및 연구 결과 정리: 2026.11.07. 상세 출처와 해석 제한은 각 슬라이드 발표자 노트에 기재');
notes(s,`${NICE}\n${FIGO}\n${DATA}\n${EXP}\n로컬: ctg_ml/runs/uc_missing_20261104/REPORT.html; ctg_ml/runs/uc_blend_followup_20261104/REPORT.html; ctg_ml/runs/all_steps_20261107/REPORT.html. 신규 학습을 수행한 발표가 아니라 기존 확인 결과를 정리한 수정본.`);
await fs.mkdir('after',{recursive:true});
for(let i=0;i<p.slides.items.length;i++){
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:.75});
 await fs.writeFile(`after/slide-${i+1}.png`,new Uint8Array(await png.arrayBuffer()));
}
await (await PresentationFile.exportPptx(p)).save('candidate.pptx');
console.log('COMPLETE: 22 slides');

