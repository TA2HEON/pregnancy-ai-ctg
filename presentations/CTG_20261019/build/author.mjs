const BLUE='#001CA0', INK='#323232', FONT='Gmarket Sans Medium', BOLD='Gmarket Sans Bold';
const BASE='C:/Users/user/Documents/ChatGPT/임산부 AI/';
const DATA='https://www.physionet.org/content/ctu-uhb-ctgdb/1.0.0/';
const ANN='https://people.ciirc.cvut.cz/~spilkjir/data.html';
function txt(s,t,x,y,w,h,size=34,color=INK,bold=false,align='left'){
 const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=t;a.text.style={typeface:bold?BOLD:FONT,fontSize:size,color,alignment:align,verticalAlignment:'top',autoFit:'none',insets:0};return a;
}
function title(s,t,n){txt(s,t,100,46,1720,110,68,BLUE,true,'center');txt(s,`${String(n).padStart(2,'0')} / 15`,1750,1017,100,32,22,'#6B7280',false,'right');}
function table(s,values,y=260,widths=null,size=32,height=440,x=110,w=1700){
 const a=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height,values,...(widths?{columnWidths:widths}:{})});
 a.borders.assign({fill:'#D6DBE8',width:1,style:'solid'});
 a.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({textStyle:{typeface:FONT,fontSize:size,color:INK},margins:{left:18,right:18,top:12,bottom:10},anchor:'center'});
 for(let i=0;i<values.length;i++)for(let j=0;j<values[0].length;j++){const c=a.getCell(i,j);c.fill=i===0?BLUE:(i%2?'#F2F5FC':'#FFFFFF');c.text.style={typeface:i===0?BOLD:FONT,fontSize:size,color:i===0?'#FFFFFF':INK,verticalAlignment:'middle'};}
 return a;
}
function note(s,body,sources=[]){s.speakerNotes.text=body+'\n\n출처\n'+sources.join('\n');}
function lines(s,items,x=115,y=250,w=1690,size=37,gap=125){items.forEach((r,i)=>{txt(s,r[0],x,y+i*gap,w,52,size,BLUE,true);txt(s,r[1],x,y+i*gap+59,w,68,31);});}

export async function build({presentation,input}){
 if(presentation.slides.items.length===2){const base=presentation.slides.getItem(1);for(let i=0;i<13;i++){const c=base.duplicate();c.moveTo(presentation.slides.items.length-1);}}
 for(let n=input.start;n<=input.end;n++){
  const s=presentation.slides.getItem(n-1);s.shapes.deleteAll();
  if(n===2){
   title(s,'CTG의 정의와 판독 정보',n);
   txt(s,'CTG (Cardiotocography)는 태아 심박수와 자궁수축을 시간에 따라 함께 기록합니다.',110,190,1700,100,39,INK,true);
   table(s,[['구성 신호','기록 내용','이번 연구의 입력'],['FHR  태아 심박수','시간에 따른 심박수 변화 (bpm)','4 Hz 수치 신호'],['UC  자궁수축','자궁수축의 발생과 시간적 변화','FHR과 동기화한 수치 신호']],340,[430,760,510],34,295);
   txt(s,'판독에서 살펴보는 정보',110,705,1700,55,40,BLUE,true);
   txt(s,'기저 심박수, 변이도, 가속·감속, 자궁수축과 심박 변화의 시간 관계',110,780,1700,100,36);
   txt(s,'CTG 분류 결과는 임상 상황과 함께 해석해야 하며, 조산 발생 여부를 직접 뜻하지 않습니다.',110,935,1700,60,29,'#6B7280');
   note(s,'CTG는 심전도 ECG의 원파형과 다릅니다. 여기서 FHR은 시간에 따른 심박수이고 UC는 자궁수축 관련 신호입니다. 외부 UC 신호의 높이를 절대 자궁내 압력으로 해석하지 않습니다. 본 발표는 수치 신호의 패턴 분류 연구이며 의료진의 진단을 대체하는 검증은 수행하지 않았습니다.', ['NICE NG229, Fetal monitoring in labour: https://www.nice.org.uk/guidance/ng229/chapter/recommendations',DATA]);
  }
  if(n===3){
   title(s,'연구 목표와 현재 검증 범위',n);
   txt(s,'장기 목표',110,200,780,65,43,BLUE,true);txt(s,'가정용 센서로 신호를 수집하고\n휴대폰에서 상태를 분석하여\n사용자에게 확인 필요 상황을 알림',110,300,780,230,43);
   txt(s,'현재 수행한 연구',1030,200,780,65,43,BLUE,true);txt(s,'공개 CTG 데이터에서\n정상과 확인필요를 구분하는\nAI 모델의 내부 기준 성능 평가',1030,300,780,230,43);
   table(s,[['현재 확인한 것','앞으로 검증할 것'],['공개 분만 중 CTG의 이진분류 성능','가정용 센서 신호와 CTG 입력의 대응'],['로컬 PC 학습과 저장 모델의 재현성','모바일 추론 속도·메모리·배터리'],['전문의 투표와 신호 품질별 오류','병원 외부 데이터 및 실제 사용 환경']],620,[850,850],31,330);
   note(s,'장기적으로 이상 알림과 의료기관 연계를 목표로 하지만, 현재 조산 예측·가정용 성능·응급도 판정·119 자동 연결을 검증한 단계는 아닙니다. 향후 하드웨어가 CTG와 같은 의미의 입력을 제공하는지는 장비와 동시에 측정한 데이터로 확인해야 합니다. 하드웨어 센서의 상세 사양은 이번 분석에서 확정하지 않았습니다. 연구 질문은 우선 전문의 CTG 패턴 라벨을 얼마나 잘 분류하는지입니다.',['사용자 연구 목표 및 로컬 실험 protocol.json']);
  }
  if(n===4){
   title(s,'보유 데이터와 라벨의 종류',n);
   table(s,[['항목','확인한 내용'],['공개 원자료','CTU-UHB / PhysioNet CTU-CHB 명칭의 동일 데이터베이스'],['수집 범위','체코 UHB에서 2010–2012년 수집한 분만 중 기록 552건'],['신호와 파일','FHR + UC, 각 4 Hz / .dat 신호와 .hea 헤더'],['기록 길이','분만 전 최대 90분 범위의 기록, 각 기록 최대 90분'],['임상 결과 정보','제대동맥 혈액 pH 등 분만 결과와 임상 정보'],['별도 전문의 판독','9명 전문의의 정상·의심·병적 평가 CSV']],230,[390,1310],32,570);
   txt(s,'이번 연구의 정답은 전문의 CTG 패턴 라벨입니다. pH 기준의 저산소증 분류와 구분합니다.',110,860,1700,100,35,BLUE,true);
   txt(s,'분만 중 데이터이므로 임신 중 장기간 가정 모니터링에 대한 직접적인 성능 근거는 아닙니다.',110,980,1650,55,27,'#6B7280');
   note(s,'ZIP 파일명에는 CTU-CHB가 들어가지만 PhysioNet URL과 연구 문헌은 CTU-UHB라는 이름도 사용합니다. 별도 데이터셋 두 개가 아닙니다. 공개 DB는 9,164개 기록에서 선정한 552건입니다. pH는 연속형 분만 결과 변수이며 현재 정상/의심/병적 판독 라벨과 동일한 정답이 아닙니다. 전문의는 CTG와 기본 임상정보를 함께 보았으므로 CTG 통계 특징만 입력하는 현재 모델과 정보 범위가 완전히 같다고 가정하면 안 됩니다. 원자료와 별도 주석의 라이선스는 각각 확인해야 하며, 주석 배포 페이지는 비상업적 사용과 인용을 명시합니다. 제품 배포 전 사용 범위를 별도 확인합니다.',[DATA,ANN,'Chudáček et al., Open access intrapartum CTG database, BMC Pregnancy and Childbirth 2014, 14:16. https://doi.org/10.1186/1471-2393-14-16']);
  }
  if(n===5){
   title(s,'분석 대상 468건의 구성',n);
   txt(s,'Step 2: 분만 1기 종료 직전 30분 구간을 사용',110,190,1700,65,40,BLUE,true);
   table(s,[['원본 552건의 처리','건수'],['분석 포함','468'],['3분류 최다 득표 동률로 제외','52'],['유효 전문의 평가 5명 미만으로 제외','1'],['FHR 유효 비율 50% 미만으로 제외','31']],300,[620,180],31,420,110,800);
   table(s,[['원래 라벨','건수','이진 라벨'],['정상','190','정상 190'],['의심','216','확인필요'],['병적','62','확인필요'],['합계','468','확인필요 합계 278']],300,[310,150,340],31,420,1010,800);
   txt(s,'집계 규칙',110,790,1700,55,37,BLUE,true);
   txt(s,'반복 판독은 전문의별 첫 평가 사용 / 정상·의심·병적 최다 득표 후 이진 통합',110,860,1700,65,32);
   txt(s,'제외 기준을 적용한 468건의 성능입니다. 552건 전체의 임상 성능으로 확대 해석하지 않습니다.',110,970,1650,55,27,'#6B7280');
   note(s,'제외 건수는 dataset_summary.json의 순차 처리 사유에 따른 상호 배타적 집계입니다. 52+1+31=84이고 552-84=468입니다. UC 유효 비율 50% 기준도 적용했지만 추가 제외 사유로 집계된 건은 없습니다. 다수결은 엄격한 과반수가 아니라 3개 클래스 중 단독 최다 득표입니다. 따라서 정상 4/의심 3/병적 2 같은 사례도 현 규칙에서는 정상입니다. 분만 2기 시작 위치가 없으면 기록 종료 직전 30분을 쓰는 규칙을 명시했습니다.',[BASE+'ctg_ml/artifacts/step2_plurality/dataset_summary.json',BASE+'ctg_ml/artifacts/step2_plurality/manifest.csv',ANN]);
  }
  if(n===6){
   title(s,'신호 전처리와 모델 입력',n);
   table(s,[['입력 형태','구성','사용 모델'],['원시 시계열','30분 × 4 Hz = 채널당 7,200개 표본\nFHR·UC + 각 채널 유효 마스크 = 4채널','1D-CNN, ResNet 계열'],['통계 특징','심박수 분포, 변동, 추세, 신호 유효 비율\nFHR–UC 관계 등 34개 기본 특징','XGBoost 등 표 기반 모델'],['특징 비교','18 / 26 / 34개 등과 시간 구간 확장 특징\n26개는 이벤트 대리 특징 8개를 제외','TabICLv2의 현재 기준 입력'],['결합 입력','파형 표현과 통계 특징을 함께 사용\n이미지·파형 결합 구조도 탐색','하이브리드 모델']],240,[300,1000,400],31,580);
   txt(s,'결측 마스크를 유지하고 파형 보간은 적용하지 않았습니다.',110,875,1700,60,37,BLUE,true);
   txt(s,'의학적 이벤트 확정값과 공학적 대리 특징을 구분하고, 결측 처리 방식은 교수님과 논의 예정',110,960,1650,65,29,'#6B7280');
   note(s,'고정 스케일은 유효 FHR에 (FHR-140)/50, UC에 UC/100을 적용합니다. 무효 표본은 입력값 0과 별도 마스크로 표시합니다. 파형에 보간·평활을 하지 않았습니다. 26개 특징에서 제외한 이벤트 항목은 중앙값 기준 공학적 proxy이며 임상적 가속·감속을 확정 검출한 값이 아닙니다. 18개 기본 특징, FHR 전용 특징, 159개 시간 특징, 175개 확장 특징 등도 로컬 탐색에 포함했습니다. 이전 이미지 결합 탐색과 후속 raw+통계 특징 fusion 실험은 구분하며, 다음 성능 표의 결합 모델은 후자와 특징 모델을 검증 단계에서 결합한 실험입니다.',[BASE+'ctg_ml/ctg/data.py',BASE+'ctg_ml/runs/broad_nested_local_v1/protocol.json',BASE+'ctg_ml/runs/fusion_nested_local_v1/protocol.json']);
  }
  if(n===7){
   title(s,'학습과 평가 데이터의 분리',n);
   txt(s,'기존 기록 ID 기준의 외부 5분할을 유지하고, 각 기록을 테스트에서 한 번씩 평가',110,190,1700,100,37,BLUE,true);
   table(s,[['TabICLv2 미세조정 기준','분할당 기록 수','역할'],['학습','280 또는 281건','모델 가중치 업데이트'],['검증','94건','학습 종료 시점과 가중치 선택'],['외부 테스트','93 또는 94건','선택을 마친 후 최종 성능 계산'],['최종 ICL 예시','374 또는 375건','선택 후 학습+검증 기록을 예시로 저장']],340,[570,400,730],32,425);
   txt(s,'주요 지표: 정확도, 확인필요 재현율, 정상 오경보율, ROC-AUC',110,830,1700,70,35);
   txt(s,'현재 결과는 반복 탐색한 내부 평가입니다. 별도 병원·시점의 외부 검증이 필요합니다.',110,935,1700,90,31,BLUE,true);
   note(s,'모든 모델의 세부 학습 크기와 튜닝 예산이 같지는 않습니다. 공통 비교는 같은 468건과 기록 ID 기준 외부 테스트 분할에 기반합니다. 특징 기반 넓은 탐색은 외부 개발 집합 내 3분할에서 선택한 뒤 외부 테스트에 적용했습니다. TabICLv2는 이번 실제 미세조정에서 원래 학습 280/281건만 역전파에 사용하고 검증 94건으로 checkpoint를 선택했습니다. 전후 비교 모두 같은 개발 기록 순서와 seed로 ICL 예시를 맞췄습니다. 임계값은 0.5입니다. 같은 기록의 구간이나 파생 이미지를 다른 분할로 나누지 않습니다. 별도 산모 식별자 검증이 없는 상태이므로 산모 단위 외부 검증을 완료했다고 표현하지 않습니다. 모든 학습은 사용자 PC에서 수행했습니다.',[BASE+'ctg_ml/runs/binary_cv5_seed42/protocol.json',BASE+'ctg_ml/runs/tabiclv2_finetune_cpu_20261019/protocol.json']);
  }
  if(n===8){
   title(s,'비교한 모델과 연구 가설',n);
   table(s,[['모델 계열','학습 방법','확인하려는 내용'],['XGBoost / CatBoost 등','통계 특징에서 오류를 보완하는 트리 학습','적은 기록 수에서의 기준 성능'],['1D-CNN / ResNet','파형의 국소 패턴과 계층적 표현 학습','수작업 통계로 놓치는 파형 정보'],['하이브리드 / 앙상블','파형 표현·특징 또는 여러 모델의 예측 결합','입력 정보 및 오답의 상호 보완'],['TabICLv2 사전학습 모델','표 데이터 기반 사전학습 + ICL 예시 활용','최신 표 기반 모델의 전이 성능'],['TabICLv2 미세조정','CTG 26개 특징으로 실제 역전파 학습','사전학습 가중치의 CTG 적응 효과']],240,[470,640,590],31,585);
   txt(s,'최신 모델이라는 이유만으로 CTG 성능 향상이 보장되지는 않았습니다.',110,895,1700,80,38,BLUE,true);
   note(s,'XGBoost는 epoch 대신 boosting round로 나무를 추가합니다. CNN은 epoch별로 역전파를 수행합니다. TabICLv2의 기본 fit은 사전학습 가중치를 바꾸지 않고 예시와 전처리를 준비하며, predict에서 ICL을 수행합니다. 이번 추가 미세조정은 FinetunedTabICLClassifier로 실제 가중치를 바꾼 별도 실험입니다. TabICLv2는 CTG 파형 전용 사전학습 모델이 아니라 표 데이터 foundation model입니다. 원 논문 성능과 현재 정확도를 직접 비교하지 않습니다. 입력·라벨·분할이 다르기 때문입니다.',['XGBoost: Chen & Guestrin, 2016. https://doi.org/10.1145/2939672.2939785','TabICLv2 official implementation: https://github.com/soda-inria/tabicl','TabICLv2: https://arxiv.org/abs/2602.11139',BASE+'ctg_ml/reports/local_model_search_20261017/summary.json']);
  }
  if(n===9){
   title(s,'같은 외부 5분할의 모델 성능',n);
   table(s,[['모델 / 실험','정확도','ROC-AUC','비교 시 주의점'],['1D-CNN 조정 실험','75.00%','0.8151','파형 입력'],['XGBoost, 26개 특징','79.06%','0.8508','특징군 비교의 관측 결과'],['파형·특징 결합 탐색 앙상블','80.13%','0.8692','개발 집합에서 구성 선택'],['특징 기반 모델 탐색 앙상블','80.77%','0.8776','개발 집합에서 구성 선택'],['TabICLv2, 26개 특징','80.56%','0.8925','사전학습 가중치 고정'],['TabICLv2, 미세조정 후 선택','80.77%','0.8927','검증 기준으로 가중치 선택']],235,[710,240,240,510],30,590);
   txt(s,'26개 특징 기준의 TabICLv2 미세조정 개선: 377건에서 378건으로 정답 1건 증가',110,870,1700,70,33,BLUE,true);
   txt(s,'참고: 18개 특징 TabICLv2의 관측 정확도 81.41%. 테스트 후 최고값으로 주 평가를 대체하지 않음',110,970,1700,55,26,'#6B7280');
   note(s,'표의 정확도는 동일 468건의 pooled OOF 예측 기준입니다. 서로 다른 모델의 학습 예산·입력·내부 선택 방식은 다르므로 완전히 동일한 튜닝 조건의 우열 검정은 아닙니다. CNN은 learning rate 0.0003 조정 run의 pooled accuracy 0.75입니다. XGBoost no_event26은 370/468입니다. Fusion ensemble_half는 375/468, broad ensemble_half는 378/468입니다. TabICL no_event26은 377/468, fine-tuned selected는 378/468입니다. TabICL 내부 특징 선택은 외부 5개 분할 모두 26개를 선택했습니다. 18개 특징의 381/468=81.41%는 사후 관측 참고값입니다. AUC 0.8927은 정확도 89.27%를 의미하지 않습니다.',[BASE+'ctg_ml/runs/neural_cv5_20261017_113453_0d6c5a/results.json',BASE+'ctg_ml/runs/feature_groups_v1/results.json',BASE+'ctg_ml/runs/fusion_nested_local_v1/results.json',BASE+'ctg_ml/runs/broad_nested_local_v1/results.json',BASE+'ctg_ml/runs/tabiclv2_nested_cpu_20261019/results.json',BASE+'ctg_ml/runs/tabiclv2_finetune_cpu_20261019/results.json']);
  }
  if(n===10){
   title(s,'TabICLv2 미세조정의 실제 결과',n);
   txt(s,'전체 약 2,755만 파라미터를 로컬 CPU에서 미세조정',110,195,1700,70,39,BLUE,true);
   table(s,[['지표','미세조정 전','미세조정 후 선택 모델'],['정확도','80.56%','80.77%'],['확인필요 재현율','83.81%','83.81%'],['정상 오경보율','24.21%','23.68%'],['정답 수','377 / 468','378 / 468']],315,[430,360,510],31,390,110,1300);
   txt(s,'실행 설정',1470,315,330,60,36,BLUE,true);txt(s,'AdamW\n학습률 1e-5\n최대 30 epoch\npatience 8',1470,400,330,260,32);
   txt(s,'분할별 실행 epoch: 16 / 11 / 8 / 13 / 11',110,770,1700,60,34);
   txt(s,'선택 epoch: 8 / 3 / 0 / 5 / 3    0은 미세조정 전 가중치',110,845,1700,60,34);
   txt(s,'5분할 모두 실제 학습을 수행했으며, 1개 분할은 검증 결과에 따라 원래 가중치로 복원',110,955,1700,65,29,'#6B7280');
   note(s,'공식 tabicl 2.2.0 FinetunedTabICLClassifier를 사용했습니다. 최대 epoch 30, learning rate 1e-5, weight decay 0.01, min_delta 0.0001, patience 8, 검증 지표 log-loss를 고정했습니다. 학습은 전체 가중치 업데이트이고 혼합정밀도는 끈 CPU 실행입니다. 총 59 optimizer step, warmup 첫 step은 learning rate 0입니다. fold 3은 validation이 좋아지지 않아 pretrained를 복원했습니다. 5개 최종 가중치를 선택한 뒤 외부 테스트를 진행했습니다. 저장 모델 10개를 재로딩했을 때 예측 오차 0, 네트워크 연결 시도 0을 확인했습니다. 현재 실험은 88% 목표에 도달하지 못했습니다. 88% 초과는 412/468 이상이므로 현재보다 34건을 더 맞혀야 합니다.',[BASE+'ctg_ml/runs/tabiclv2_finetune_cpu_20261019/protocol.json',BASE+'ctg_ml/runs/tabiclv2_finetune_cpu_20261019/results.json',BASE+'ctg_ml/runs/tabiclv2_finetune_cpu_20261019/audit.json','https://github.com/soda-inria/tabicl#fine-tuning']);
  }
  if(n===11){
   title(s,'오답은 전문의 의견이 갈린 기록에 집중',n);
   table(s,[['현재 이진 라벨 지지율','전체','오답','정확도'],['3분의 2 미만','79건','34건','57.0%'],['3분의 2 이상, 80% 미만','174건','42건','75.9%'],['80% 이상','215건','14건','93.5%']],245,[740,240,240,480],34,360);
   txt(s,'오답 90건 중 76건은 전문의 지지율 80% 미만 집단에 속함',110,675,1700,75,39,BLUE,true);
   txt(s,'정상 기록만 비교해도 지지율 80% 미만은 130건 중 43건,\n80% 이상은 60건 중 2건을 잘못 분류',110,775,1700,120,35);
   txt(s,'93.5%는 사후 하위집단 분석 결과입니다. 전체 정확도 80.77%를 대체하지 않습니다.',110,965,1700,65,29,'#6B7280');
   note(s,'지지율은 현재 이진 라벨에 찬성한 유효 전문의 수 / 유효 전문의 수입니다. 원래 세 클래스의 최다 득표율과 다릅니다. 클래스 구성도 다르므로 단순 집단 차이를 인과관계로 해석하면 안 됩니다. 정상 및 의심 내부에서도 지지가 높은 집단에서 오류율이 낮았습니다. 병적은 지지가 낮은 집단이 5건뿐이어서 일반화하기 어렵습니다. 전문의 의견 일치가 의학적으로 완벽한 정답을 보장하지는 않습니다. 하위집단에 맞춰 어려운 기록을 제외한 새 성능처럼 제시하지 않습니다.',[BASE+'ctg_ml/reports/tabicl_error_audit_20261019/analysis.json',BASE+'ctg_ml/reports/tabicl_error_audit_20261019/all_records.csv']);
  }
  if(n===12){
   title(s,'실제 오답에서 확인한 두 가지 문제',n);
   txt(s,'라벨 집계 충돌: 기록 1149',110,185,820,65,39,BLUE,true);
   txt(s,'정상 4명 / 의심 3명 / 병적 2명\n3분류 최다 득표: 정상\n이진 투표로 합치면: 확인필요 5명',110,265,820,170,33);
   txt(s,'같은 구조의 11건 중 8건을 현 라벨과 다르게 예측',110,455,820,95,31);
   txt(s,'신호가 충분해도 놓침: 기록 1446',1030,185,780,65,39,BLUE,true);
   txt(s,'FHR 유효 98.6%, 투표 1 / 1 / 7명\nTabICL 확인필요 점수 5.6%\nXGBoost와 기존 앙상블도 정상 예측',1030,265,780,170,33);
   txt(s,'판독 구간 정렬과 파형 특징을 우선 점검할 사례',1030,455,780,95,31);
   s.images.add({path:BASE+'presentations/CTG_20261019/build/record1446.png',position:{left:110,top:565,width:1700,height:389},fit:'contain',alt:'기록 1446 실제 모델 입력의 FHR 및 UC 파형. 결측은 연결하지 않음.'});
   txt(s,'그림: 기록 1446의 실제 30분 입력. 라벨 변경·결측 보간 없이 분석',110,982,1700,45,27,'#6B7280');
   note(s,'11건은 현 3분류 plurality 후 병합 방식과 처음부터 binary vote를 집계하는 방식의 차이입니다. 모든 사례가 정상4/의심3/병적2이고 현 라벨은 정상입니다. 별도로 binary tie 2건이 있습니다. 라벨 오류라고 단정하거나 테스트 정답을 바꾸지 않았습니다. 기록1446은 높은 유효 신호 비율과 높은 확인필요 지지율에서도 세 모델이 공통으로 놓친 예입니다. 파형 판독을 새로 확정하지 않았습니다. 그림은 dataset.npz의 고정 정규화를 역변환한 실제 입력을 표시한 기존 연구 그림 일부입니다. 30분 구간 기준은 manifest의 [7200,14400), Pos.II.st.입니다. 데이터 구간과 전문가 평가 범위, 기본 임상정보 차이, 추출 특징을 함께 확인할 예정입니다.',[BASE+'ctg_ml/reports/tabicl_error_audit_20261019/example_selection.json',BASE+'ctg_ml/artifacts/step2_plurality/manifest.csv',BASE+'ctg_ml/reports/tabicl_error_audit_20261019/actual_error_examples.png']);
  }
  if(n===13){
   title(s,'성능 개선과 병원 협의 항목',n);
   table(s,[['우선순위','다음 작업','확인할 산출물'],['1. 라벨·구간 점검','집계 충돌 11건 + 동률 2건 검토\n지지율 높은 오답 14건의 입력과 특징 대조','판독 기준과 구간 정렬 확인표'],['2. 모델 개선','시간 구간 특징, 일부 층 미세조정\n모델 간 오답을 활용한 결합 비교','검증 데이터에서 선택한 새 설정'],['3. 병원 외부 데이터','비식별 기록 ID, 원시 FHR·UC, 시각·단위\n임신 주수, 측정·분만 시점, 판독·결과 정보','데이터 사전과 외부 검증 계획'],['4. 연구 범위 확정','정상·확인필요 기준, 결측 처리\n사용 환경과 알림의 평가 단위 협의','IRB·수집 설계에 반영할 합의사항']],240,[360,900,440],31,570);
   txt(s,'병원이 이미지만 제공하는 경우: 시간·진폭 축, 속도·축척, 대응 라벨을 함께 요청',110,865,1700,75,34,BLUE,true);
   txt(s,'이미지에서 추출한 신호는 원시 신호와 동등하다고 가정하지 않고 추출 오차를 별도 검증',110,965,1700,60,28,'#6B7280');
   note(s,'환자 수를 임의의 숫자로 확정하지 않습니다. 목표 사건 정의, 기간별 정상/확인필요/조산 등 가용 건수, 라벨 가용성, 효과 크기와 원하는 신뢰구간에 따라 병원과 설계합니다. 현재 모형은 조산 예측 모형이 아니므로 조산 여부를 목적변수로 전환하려면 측정시점 기준 예측기간과 분만주수 등 정답 정의가 별도로 필요합니다. 원시 수치가 없을 때 그래프 이미지의 축·기록속도·캘리브레이션·비식별 키를 요청하고 신호 재구성의 검증 집합이 필요합니다. 성능 개선은 검증 집합에서 선택하고 외부 테스트를 튜닝 도구로 사용하지 않습니다.',[BASE+'ctg_ml/reports/tabicl_error_audit_20261019/analysis.json','향후 연구·병원 협의 제안, 미시행']);
  }
  if(n===14){
   title(s,'모바일 온디바이스 배포 계획',n);
   txt(s,'학습은 PC에서 수행하고, 휴대폰에서는 신호 처리와 추론을 실행하는 구조를 목표로 함',110,185,1700,100,38,BLUE,true);
   table(s,[['단계','개발 내용','검증 항목'],['신호 입력','초기에는 저장 CTG 재생\n이후 센서 연결과 시간 동기화','누락·연결 끊김·측정 품질'],['모델 실행','경량 CNN / 특징 기반 모델 후보 비교\nONNX Runtime Mobile 등 배포 경로 검토','변환 전후 예측 일치·지원 연산'],['휴대폰 평가','Android 또는 iOS 실기기에서 측정','지연시간·메모리·발열·배터리'],['알림 화면','정상·확인필요 결과와 신호 품질 표시\n연속 판단 결과를 이용한 알림 정책','오경보/시간·검출 지연·미검출']],330,[330,850,520],31,500);
   txt(s,'30분 창의 순차 갱신부터 검증하고, 짧은 창은 별도 실험으로 평가',110,880,1700,60,33,BLUE,true);
   txt(s,'TabICLv2 모바일 실행과 119 자동 연계는 아직 검증하지 않았으며 후속 단계로 분리',110,970,1700,55,28,'#6B7280');
   note(s,'ONNX Runtime은 Android와 iOS를 지원합니다. 변환만으로 모바일 배포가 완료되는 것은 아닙니다. 실제 전처리, 지원 연산, 예측 일치, 성능과 배터리를 측정해야 합니다. TabICLv2는 가중치뿐 아니라 ICL 예시 또는 캐시와 전처리도 필요하므로 바로 휴대폰 탑재 가능하다고 가정하지 않습니다. 경량 모델과 연구용 기준 모델을 비교한 뒤 선택합니다. 30분 창을 1분 간격 등으로 갱신하는 주기는 후보이며 확정하지 않았습니다. 최초 창이 채워지기 전 표시와 연결 끊김 시 판단 보류를 설계해야 합니다. 현재 기록 단위 성능은 실제 시간당 오경보와 같지 않습니다. 경보 임계값과 응급 연계는 임상의 협의 및 별도 검증 대상으로 둡니다. 연구용 데이터·주석의 이용 조건도 제품 적용 전에 검토합니다.',['ONNX Runtime Mobile: https://onnxruntime.ai/docs/tutorials/mobile/','TabICLv2 context/cache: https://github.com/soda-inria/tabicl',ANN,'향후 개발 계획, 모바일 실기기 검증 미수행']);
  }
  if(n===15){
   title(s,'11월 12일 모델 발표 준비 일정',n);
   txt(s,'2026년 11월 12일, CTG 분류 모델과 연구 진행 결과 발표 예정',110,190,1700,95,44,BLUE,true);
   table(s,[['기간','진행 계획','발표 준비물'],['10/19까지 완료','데이터 정리, 모델 비교, 미세조정, 오답 분석','5분할 성능표와 재현 가능한 모델'],['10/20–10/26 제안','라벨 집계·입력 구간·고신뢰 오답 점검','13건 라벨 검토표 / 14건 오답 분석'],['10/27–11/02 제안','개선 설정 비교와 모바일 후보 선정','검증 결과 / 변환 가능성 확인'],['11/03–11/11 제안','모바일 재생 데모와 발표자료 정리','가능 시 실기기 지표 / 미완료 항목 명시'],['11/12 예정','모델 발표 및 피드백 반영','현재 성능, 한계, 병원 연계 계획']],330,[390,800,510],31,470);
   txt(s,'지도교수님 논의 요청',110,855,1700,60,37,BLUE,true);
   txt(s,'이진 라벨 집계 원칙 / 결측 처리 기준 / 병원 데이터 수집 범위 / 모바일 알림 평가 목표',110,930,1700,80,32);
   note(s,'11월 12일 모델 발표는 사용자께서 지정한 예정 일정입니다. 그 이전의 세부 기간과 산출물은 이번 자료에서 제안한 준비 계획이며 확정된 병원 일정이 아닙니다. 모바일 데모는 실기기와 센서 준비 상황에 따라 저장 CTG 재생부터 진행합니다. 기능을 검증하지 못하면 완료된 것처럼 발표하지 않습니다. 이번 발표의 결론은 공개 데이터에서 내부 기준 정확도 약80%를 확보했고, 전문의 의견 불일치와 특징 표현의 한계를 확인했으며, 라벨·구간 검토와 외부 검증을 거쳐 모바일 적용을 추진한다는 것입니다.',['사용자 지정 발표 예정일: 2026-11-12','10/20–11/11 세부 일정: 제안']);
  }
 }
 await presentation.render({slide:Array.from({length:input.end-input.start+1},(_,i)=>input.start-1+i)});
 return {count:presentation.slides.items.length,completed:[input.start,input.end]};
}
