# CTU-UHB 1D-CNN 및 XGBoost 연구 프로젝트

## 로컬 5분할 학습과 실시간 화면

`Train-CV-Live.cmd`를 더블클릭하면 이 PC의 Python과 GPU(CUDA가 없으면 CPU)로 수치 CNN 5개와 작은 1D ResNet 5개를 처음부터 학습합니다. 브라우저가 자동으로 열려 진행 횟수, epoch, 손실 곡선, 검증 Macro-F1, 검증 정확도를 1초마다 갱신합니다. localhost의 임의 포트를 사용하며 서버는 127.0.0.1에만 바인딩합니다. 외부 라이브러리 CDN, 클라우드 학습, 데이터 업로드를 사용하지 않습니다.

각 실행은 새 결과 폴더를 만들며 `console.log`, `protocol.json`, 각 fold의 `model.pt`·`history.csv`·`training_metadata.json`, 모델별 OOF 예측, `results.json`, `REPORT.md`를 남깁니다. 완료 후 `training_snapshot.html`은 서버 없이 열 수 있는 고정 결과 화면입니다. `View-CV-Results.cmd`는 최근 실행 결과를 보기만 하며 재학습하지 않습니다.

학습은 브라우저를 닫아도 계속됩니다. 실행 터미널을 닫거나 Ctrl+C를 누르면 진행 중 학습도 중단되므로 터미널은 유지하세요. 완료 후에도 결과 서버는 계속 실행되며 Ctrl+C로 종료할 수 있습니다. 중단한 실험을 이어 학습하는 기능은 없으며 다시 실행하면 새 폴더에서 시작합니다.

최대 40 epoch, 검증 Macro-F1(동률이면 logloss)로 선택, patience 8. 기존 XGBoost와 같은 5분할을 검증하고 기존 XGBoost OOF 결과를 재사용합니다. 모든 신경망 학습 후 테스트 예측을 생성합니다. 기록별 파형·결측 마스크·라벨을 변경하지 않습니다. 두 신경망에 같은 훈련 설정을 사용했으므로 각 모델의 최적 성능을 탐색한 비교는 아닙니다.

첫 실행 결과: CNN 정확도 73.5%, 작은 ResNet 72.9%, 기존 XGBoost 76.5%. [5분할 보고서](runs/neural_cv5_local_v1/REPORT.md). 기존 한 번의 94건 테스트와 다른 평가이며 외부 검증이 아닙니다. 모델별 결측률 그룹 성능과 분할 간 표준편차를 함께 기록했습니다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Train-CV-Live.ps1 -Epochs 40
# 새 학습 없이 최근 결과 보기
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Train-CV-Live.ps1 -ViewOnly
```

## 가로 해상도 보존 이미지 실험

`Train-HighRes.cmd`를 더블클릭하면 원본 30분을 5분 이미지 6개(각 128×1200, 가로 1픽셀=0.25초)로 만들고 공유 CNN과 시간순 GRU로 정상/확인 필요를 학습합니다. 6개 이미지는 한 기록으로 묶고 30분 라벨 하나만 적용합니다. 기존과 같은 280/94/94 분할, 최대 40 epoch, 검증 Macro-F1 기준 patience 8, 임계값 0.5입니다. 내부 특징 추출에는 다운샘플링이 있습니다.

첫 실행은 17 epoch에서 종료하고 검증으로 9 epoch 체크포인트를 선택했습니다. 테스트 정확도 71.3%, 확인 필요 재현율 69.6%, 정상 오탐률 26.3%입니다. 기존 이미지 모델(70.2% / 58.9% / 13.2%)보다 재현율은 높지만 정상 오탐도 늘었으며, 수치 모델 정확도 77.7%에는 미치지 못했습니다. [실험 보고서](runs/highres_image_seed42_v1/REPORT.md).

CNN 구조와 GRU도 함께 바뀌었으므로 해상도만의 효과를 증명하지 않습니다. 기존에 확인한 단일 테스트 분할에서의 탐색적 비교입니다. 실제 병원 이미지 입력·ONNX 변환·휴대폰 속도 측정은 포함하지 않습니다. 기존 결합 모델 코드는 그대로 유지합니다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Train-HighRes.ps1 -Epochs 40
```

## 수치 + CTG 이미지 결합 모델

`Train-Hybrid.cmd`를 더블클릭하면 동일한 학습 280 / 검증 94 / 테스트 94 분할에서 signal(1D-CNN), image(2D-CNN), hybrid(특징 연결)을 각각 처음부터 학습합니다. GPU가 있으면 자동 사용합니다. 기본 최대 40 epoch, 검증 Macro-F1 기준 patience 8로 조기 종료합니다. 각 epoch의 학습 손실·검증 성능이 화면과 `history.csv`에 기록됩니다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Train-Hybrid.ps1
# 결합 모델만 학습
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Train-Hybrid.ps1 -Mode hybrid -Epochs 40
```

이미지는 동일 수치 기록에서 자동 생성하는 128×512 고정축 FHR/UC 두 패널입니다. 정답·환자 ID·임상정보는 이미지 픽셀에 포함하지 않고, 신호가 없는 구간은 연결하지 않습니다. 실제 병원 이미지 학습이나 새로운 환자 추가가 아닙니다. 결합 모델은 각 분기의 64차원 특징을 연결하고 정상/확인 필요를 출력합니다.

실행 결과: 수치만 77.7%, 이미지만 70.2%, 결합 72.3%로 이번 설정에서는 개선되지 않았습니다. [결합 실험 보고서](runs/hybrid_20261014_173558_204_fe85bf/REPORT.md). 각각 15/19/10 epoch을 실행하고 검증으로 7/11/2 epoch 체크포인트를 선택했습니다. 단일분할 탐색 결과이며 모델 크기가 다르고 외부 검증은 아닙니다.

각 결과 폴더에 `model.pt`, `history.csv`, `metrics.json`, `contract.json`을 저장합니다. 새 CTU 호환 수치 입력은 `train_hybrid.py predict --model-dir runs/실행폴더/hybrid --input-npy 입력.npy`로 분석하며 이미지는 내부에서 생성합니다. 입력은 4Hz·30분 `[7200,2]` FHR/UC 배열이고 신호 품질 기준을 적용합니다. 임의의 병원 스캔 이미지를 직접 넣는 기능과 ONNX 변환은 포함하지 않았습니다. Pillow가 이미지 생성에 필요하며 현재 환경에 설치되어 있습니다.

## 내 컴퓨터에서 이진 모델 학습하기

현재 PC의 프로젝트 Python 환경 `.venv-ctg`와 원본 ZIP·전문가 판독·전처리 자료를 사용합니다. 다시 설치하거나 API 키를 입력할 필요가 없습니다. **`Train-Binary.cmd`를 더블클릭하면 정상 / 확인 필요 이진 모델을 학습합니다.** PowerShell 실행 허용은 해당 실행 프로세스에만 적용하며 시스템 정책을 변경하지 않습니다.

기본값은 **단일 분할(Holdout)** 입니다. 학습 280건 / 검증 94건 / 테스트 94건을 고정해 사용하고, 검증 손실로 학습 종료 지점을 선택한 뒤 테스트합니다. CPU로 실행하므로 GPU가 필요하지 않습니다. `Train.ps1`은 기존 3분류용이므로 이진 분류에는 `Train-Binary.ps1`을 사용하세요.

```powershell
cd 'C:\Users\user\Documents\ChatGPT\임산부 AI\ctg_ml'
# 기본: 학습/검증/테스트가 분리된 단일 모델
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Train-Binary.ps1

# 선택: 최대 학습 단계 변경(실제 종료는 검증 데이터로 결정)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Train-Binary.ps1 -MaxRounds 1000

# 선택: 기존 설정으로 5분할 교차검증
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Train-Binary.ps1 -Mode CrossValidation

# 선택: 전체 468건으로 개발용 모델 학습. 새로운 테스트 성능은 산출하지 않음
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Train-Binary.ps1 -Mode FinalAll
```

각 실행은 날짜와 고유 번호가 붙은 새 `runs/binary_*` 폴더를 만들며 이전 결과를 덮어쓰지 않습니다. 같은 데이터·설정·seed면 동일한 결과가 나오는 것이 정상입니다. 데이터를 바꾸지 않은 재실행은 새 데이터를 추가 학습하는 작업이 아닙니다.

단일 분할 결과 파일:

- `REPORT.md`: 읽기 쉬운 평가 결과
- `metrics.json`: 검증·테스트 지표(두 집합을 구분)
- `training_plan.json`: 학습 설정과 분할 기록 ID
- `model/model.json`: 학습된 XGBoost
- `model/history.csv`: 단계별 검증 손실
- `model/metadata.json`: 선택된 단계, 학습 가중치
- `model/contract.json`: 입력·출력 규격
- `test_predictions.csv`: 테스트 기록별 정답·예측

학습 모델에 새 CTG 수치를 넣으려면 `binary_model.py predict --model-dir 'runs/실행폴더/model' --input-npy '입력.npy'`를 사용합니다. 입력은 4Hz·30분 `[7200,2]` FHR/UC 원수치 배열이며 CTU의 단위와 호환돼야 합니다. 원시 ECG/EHG 입력은 지원하지 않습니다.

실행 확인: 학습 280 / 검증 94 / 테스트 94, 선택 344단계, 테스트 정확도 77.7%, 확인 필요 재현율 75.0%, 정상 특이도 81.6%. 이는 단일분할의 결과이며 5분할 정확도 76.5%를 대체하거나 성능 향상을 입증하는 값이 아닙니다. 이미 살펴본 데이터이므로 반복 튜닝 후 점수를 독립 검증 성능으로 주장하지 마세요. 병원 데이터는 입력·라벨 규격을 확인하고 산모 단위로 새 평가군을 분리해야 합니다.

`FinalAll` 모드는 보관된 `runs/binary_cv5_seed42`의 내부 검증 선택 단계 중앙값을 사용합니다. 원본·전처리 자료 또는 해당 교차검증 폴더가 없으면 오류를 보고 중지합니다. 새 데이터는 기존 전처리 자료를 덮어쓰지 말고 별도 설정으로 준비해야 합니다.

**단일 이진 모델 학습 완료:** Step 2 468건 전체로 정상 / 확인 필요 XGBoost를 학습해 [모델](runs/binary_final_seed42/model.json)과 [사용 안내](runs/binary_final_seed42/REPORT.md)를 저장했습니다. 특징 34개, 학습 트리 수 203개(5개 내부 검증 선택값의 중앙값), seed 42입니다. 이 모델의 새로운 독립 평가 성능은 없으며, 아래 76.5%는 이전 교차검증 성능입니다. `binary_model.py predict --model-dir runs/binary_final_seed42 --input-npy 입력.npy`로 CTU와 호환되는 4Hz·30분·FHR/UC 수치 배열 `[7200,2]`을 분석할 수 있습니다. 신호 품질 불량은 분류하지 않습니다. 원시 ECG/EHG와 직접 연결하는 기능은 아닙니다.

**정상 / 확인 필요 이진 분류:** 기존 Step 2 468건에서 정상 190건과 의심·병적 278건으로 XGBoost를 재학습했습니다. 동일한 5분할·기존 특징 34개·임계값 0.5에서 정확도 76.5%, Macro-F1 0.759, ROC-AUC 0.848, 확인 필요 재현율 77.3%, 정상 오탐률 24.7%였습니다. 기존 병적 62건 중 56건을 확인 필요로 분류했지만 병적 자체를 구분하는 모델은 아닙니다. 이전 계층 분류의 첫 단계와 동일한 설정·예측이 재현됐습니다. [이진 분류 보고서](runs/binary_cv5_seed42/REPORT.md). 실행: `python evaluate_binary.py --output runs/새폴더`. 3분류와 목표가 다르며 독립 외부 검증이나 조산 예측 성능이 아닙니다.

**Step 1 학습 구간 추가 실험:** 별도 Step 1 정답과 품질 기준을 충족하는 438개 구간(정상 235, 의심 178, 병적 25)을 확인했습니다. 각 분할의 학습 기록에만 추가해 학습 구간 수를 280~281개에서 539~547개로 늘리고, 기존 Step 2 검증·평가는 유지했습니다. 정확도는 65.6%로 같았고, Macro-F1은 0.622 → 0.614, 병적 발견은 32/62 → 29/62로 개선되지 않았습니다. 기존 모델을 유지합니다. [Step 1 보고서](runs/step1_cv5_seed42/REPORT.md). 재현: `python evaluate_step1.py --output runs/새폴더`. 비상업적 연구용이며 독립 산모 수 증가나 상업적 이용 허가를 뜻하지 않습니다.

**시간 구간·지속·회복 특징 실험:** 같은 468건·5분할에서 기존 XGBoost 예측을 재현한 뒤, 특징을 34개에서 159개(시간 구간), 175개(지속·회복 포함)로 확장했습니다. 정확도는 65.6% → 63.5% → 63.2%, 병적 발견은 32/62 → 25/62 → 25/62로 개선되지 않았습니다. 기존 모델을 유지합니다. [실험 보고서](runs/temporal_cv5_seed42_v2/REPORT.md). 재실행: `python evaluate_temporal.py --output runs/새폴더`. 별도 실험 모델의 특징 추출은 `ctg.temporal_features.extract_variant`를 사용하며 기존 `run.py predict`와 혼용하지 않습니다. 원인이나 다른 시간 구간 설계의 효과를 단정할 수 없는 탐색적 결과입니다.

**2단계 XGBoost 추가 평가:** 기존과 동일한 5분할에서 정상/의심·병적 → 의심/병적을 순차 분류했습니다. 두 단계 0.5 고정 기준에서 정확도 63.7%, Macro-F1 0.601, 병적 발견 31/62건으로, 직접 3분류의 65.6%, 0.622, 32/62건을 넘지 못했습니다. [계층 분류 보고서](runs/hierarchical_cv5_seed42/REPORT.md)에 단계별 누락과 오탐을 기록했습니다. 재실행은 `evaluate_hierarchical.py --output runs/새폴더`입니다.

**최신 기준 평가 — 5분할 교차검증:** 동일한 468건을 각 기록당 한 번씩 학습 밖에서 평가했습니다. CNN 정확도 56.0%·Macro-F1 0.521·병적 재현율 41.9%, XGBoost 정확도 65.6%·Macro-F1 0.622·병적 재현율 51.6%입니다. [전체 보고서](runs/cv5_fixed_seed42/REPORT.md)에 분할별 변동·혼동행렬·한계를 기록했습니다. 새 실험은 `evaluate_cv.py --output runs/새폴더`로 실행하며, 설정 탐색 없이 고정 설정과 별도 내부 검증으로 조기 종료합니다. 아래 단일분할 결과와 구분해 읽으세요.

**2026-10-13 추가 실험:** Hugging Face PatchTST 분류 모델을 추가하고 같은 시험 94건으로 비교했습니다. 정확도 55.3%, Macro-F1 0.509로 이번 설정에서는 기존 CNN을 넘지 못했습니다. [추가 실험 설명과 실행 방법](PATCHTST_EXPERIMENT.md)을 참고하세요.

실제 CTU-UHB 수치 파형과 별도로 공개된 전문가 판독 CSV를 연결해 정상·의심·병적 3분류 모델을 학습합니다. **분만 중 전문의 판독을 재현하는 연구용 프로젝트**입니다. 가정용 산전 CTG, 실시간 임상 경보, 응급 여부 또는 119 연계는 검증하거나 구현하지 않았습니다.

## 현재 설정

| 항목 | 설정 |
|---|---|
| 판독 대상 | `eval_step2`: 분만 1기 종료 직전 30분 |
| 모델 출력 | `0=normal`, `1=suspicious`, `2=pathological` |
| 원본 판독 코드 | `1=normal`, `2=suspicious`, `3=pathological`, `-1=판독 불가` |
| 반복 판독 | 기록·전문가별 CSV 첫 행만 사용. 시간상 첫 판독이라고 가정하지 않음 |
| 합의 | 유효표 중 유일한 최다 득표. 동률 제외. 유효 전문가 최소 5명 |
| 품질 | FHR 유효 비율과 UC 유효 비율 각각 50% 이상 |
| 분할 | 기록 단위, 계층화 60/20/20, seed 42, 두 모델 동일 분할 |
| CNN 입력 | float32 `[batch, 4, 7200]`: FHR, UC, FHR 유효 마스크, UC 유효 마스크 |
| CNN | 작은 1D 합성곱 4개 블록과 분류층, 가중 교차엔트로피 |
| XGBoost | 동일 구간에서 추출한 통계·이벤트 대용 특징, 클래스별 표본 가중치 |
| 모델 선정 | CNN은 검증 Macro-F1, XGBoost는 검증 log-loss로 조기 종료 |
| 평가 | 시험 세트의 Macro-F1, 클래스별 precision/recall/F1, 혼동행렬 |

이는 원 논문의 유일한 공식 라벨 집계 규칙이 아니라 이 프로젝트의 명시적인 예비 연구 설정입니다. 테스트 결과를 보고 설정을 반복 변경하면 시험 세트에 과적합할 수 있습니다. 설정 탐색은 훈련·검증 세트에서만 하고, 논문용 성능은 기록별 교차검증·외부 검증으로 보완해야 합니다.

## 실행

현재 작업 폴더의 상위에 `.venv-ctg` 가상환경을 구성했습니다. 기존 Python의 PyTorch/CUDA·NumPy·SciPy를 공유하고 추가 패키지는 가상환경에 설치했습니다. GPU를 사용할 수 없으면 CNN은 CPU로 실행합니다.

PowerShell에서 이 README가 있는 `ctg_ml` 폴더로 이동해 실행합니다.

두 모델 재학습과 CNN ONNX 내보내기는 `& .\Train.ps1`로 한 번에 실행할 수도 있습니다. 이 명령은 이미 준비된 데이터에 대해 새 시간표시 폴더를 만들어 실행합니다. PowerShell 실행 정책상 스크립트를 허용하지 않는 환경에서는 아래 Python 명령을 사용하세요.

```powershell
# 준비된 데이터의 출처와 구간·라벨·분할은 artifacts 폴더에서 확인
Get-Content .\artifacts\step2_plurality\dataset_summary.json

# 실제 실행을 마친 모델들의 성능 비교
& '..\.venv-ctg\Scripts\python.exe' run.py compare

# 새 실험: 기존 모델을 덮어쓰지 않고 별도 폴더에 학습
& '..\.venv-ctg\Scripts\python.exe' run.py --run-dir runs/experiment02 train --model both

# 새 실험의 CNN을 ONNX로 변환하고 출력 일치 검증
& '..\.venv-ctg\Scripts\python.exe' run.py --run-dir runs/experiment02 export

# 초기 실행 모델로 단일 기록을 예측 (전문의 판독 결과를 입력으로 사용하지 않음)
& '..\.venv-ctg\Scripts\python.exe' run.py predict --model cnn --record 1340
& '..\.venv-ctg\Scripts\python.exe' run.py predict --model xgboost --record 1340

# 기록 시작 후 40분 시점까지의 최근 30분만 분석: 미래 샘플은 사용하지 않음
& '..\.venv-ctg\Scripts\python.exe' run.py predict --model cnn --record 1340 --end-minutes 40

# 핵심 데이터·라벨·분할·모델 검증
& '..\.venv-ctg\Scripts\python.exe' -m unittest discover -s tests -v
```

`1340`은 명령 설명용 ID입니다. 실제 성능 확인은 `test_predictions.csv`의 시험 기록으로 하세요. 임의의 `--end-minutes` 구간에는 Step 2 정답이 대응하지 않을 수 있으므로 이를 구간별 정확도 평가로 사용하면 안 됩니다. 추론 명령은 시험 예측이며 알람 판단을 출력하지 않습니다.

### 다른 환경에서 처음 설치

Python 3.11~3.13과 별도 가상환경을 권장합니다. GPU용 PyTorch 설치는 해당 CUDA 환경에 맞는 PyTorch 공식 설치 방법을 따르세요.

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
# config.json의 zip_path와 annotations_path를 실제 파일 위치로 변경
& '.\.venv\Scripts\python.exe' run.py prepare
& '.\.venv\Scripts\python.exe' run.py train --model both
& '.\.venv\Scripts\python.exe' run.py export
```

라이브러리 버전 범위는 `requirements.txt`, 이 PC에서 실제 사용한 버전은 각 모델의 `run_metadata.json`과 `environment_versions.json`에 기록됩니다. 다른 환경에서는 호환성을 다시 확인하세요. 데이터 파일을 자동 다운로드하거나 상업 이용을 승인하지 않습니다.

## 파일 구성

```text
config.json                      데이터 위치, 품질·라벨·학습 설정
Train.ps1                        준비된 데이터로 두 모델을 새 폴더에 재학습
ctg/data.py                      WFDB 읽기, 라벨 집계, 구간 선택, 공통 전처리
ctg/features.py                  XGBoost용 특징 계산
ctg/model.py                     경량 1D-CNN
ctg/pipeline.py                  준비 / 학습 / 평가 / ONNX / 예측
tests/test_pipeline.py           누락·라벨·구간·분할 검증
artifacts/step2_plurality/
  dataset.npz                    두 모델 공통 입력·특징·분할
  manifest.csv                   552건 포함/제외 사유, 구간과 분할
  dataset_summary.json           출처 해시, 집계와 준비 당시 설정
runs/step2_plurality_seed42/
  comparison.json                두 모델의 동일 시험 세트 비교
  cnn/model.pt                   PyTorch 체크포인트
  cnn/model.onnx                 모바일 배포 검토용 ONNX
  cnn/mobile_contract.json       입력 순서·전처리·변환 검증·PC 벤치마크
  cnn/conversion_fixture.npz     모바일 구현과 비교할 검증용 입력·출력
  xgboost/model.json             검증에서 선택한 트리까지만 저장한 모델
  xgboost/feature_schema.json    특징 이름과 순서
  xgboost/feature_importance.csv 트리 gain 중요도 (인과관계 아님)
  각 모델/metrics.json          검증·시험 지표 및 혼동행렬
  각 모델/test_predictions.csv  시험 기록별 정답과 예측
  각 모델/history.csv           검증 학습 곡선 수치
  각 모델/run_metadata.json     실행 설정·버전·데이터 해시
```

준비 결과가 이미 있으면 `prepare`가 덮어쓰지 않습니다. 라벨이나 품질 규칙을 바꾸려면 `config.json`을 다른 이름으로 복사하고 `artifact_dir`, `run_dir`를 새 폴더로 지정한 뒤 `--config 새설정.json prepare`부터 실행하세요. `strict_majority`와 반복 판독 `last`를 선택할 수 있습니다. 서로 다른 정답·제외 규칙의 성능을 동일한 모집단 성능으로 직접 비교하면 안 됩니다.

## 구간 연결과 데이터 누출 방지

- `Pos. II.st.`는 분만 2기 시작 위치(샘플 수)입니다. 일반 기록은 그 위치 직전 7,200개 샘플을 선택합니다. **분만 직전 마지막 30분과 다릅니다.**
- `Pos. II.st.=-1`은 분만 2기가 없는 기록이며 마지막 7,200개 샘플을 사용합니다. 정확한 주석 도구와의 정렬 확인 전까지 이 규칙은 명시적인 연구 가정입니다. `manifest.csv`에 `record_end_no_stage2`로 표시합니다. 경계는 0 기반 오프셋으로 해석했습니다.
- 모든 대상은 4 Hz이고 원본 WFDB 배율과 기준점을 적용합니다. 30분보다 짧은 구간을 늘리거나 임의로 정답을 붙이지 않습니다.
- 분할은 기록별로 고정합니다. 같은 기록에서 추가 창을 만들 경우에도 원래 기록의 분할을 유지해야 합니다. 별도 산모 식별자가 없으므로 기록 간 동일 산모 여부까지 증명할 수는 없습니다.
- pH, BE, Apgar, 출생체중, 분만 방식, 기록 번호, 전문가 투표 수는 모델 입력이 아닙니다. 분만 단계는 후향적 학습 구간 정렬에만 사용합니다.
- 짧은 창에 30분 판독 라벨을 그대로 복사하는 학습은 구현하지 않았습니다.
- 클래스 가중치는 훈련 세트에서만 계산합니다. 시험 세트는 학습·조기 종료에 사용하지 않습니다.

## 전처리와 특징의 의미

신호를 평활화하거나 결측을 선으로 이어 붙이지 않습니다. FHR은 유한한 `0 < 값 <= 250`, UC는 유한한 `0 <= 값 <= 200`을 사용합니다. 이 상한은 초기 공학적 품질 필터이며 임상 정상·비정상 경계가 아닙니다. UC는 장비 상대 단위이며 mmHg가 아닙니다. UC가 창 전체에서 0이거나 비유효하면 전체 UC를 사용할 수 없는 것으로 처리하지만, 정상적으로 기록된 UC 중 0은 유지합니다.

CNN은 유효 FHR을 `(FHR-140)/50`, UC를 `UC/100`으로 고정 변환합니다. 누락 위치는 두 신호 모두 0으로 채우되 각각의 유효 마스크를 별도 채널로 전달합니다. 데이터 전체 평균으로 정규화하지 않습니다. 범위 내 센서 오류·산모 심박 혼입은 이 간단한 필터로 검출하지 못합니다.

XGBoost에는 분위수·표준편차·인접 유효 표본 차이·분 단위 범위·추세·신호 누락·UC 피크와 상관관계를 입력합니다. `event_*_proxy`는 구간 중앙값에서 15 bpm 이상 벗어난 상태가 15초 이상 유지되는 단순 특징입니다. **의학적으로 검증된 기저선/가속/감속 검출기가 아닙니다.** 인접 FHR 차이를 ECG 기반 HRV나 임상 STV라고 부르면 안 됩니다. UC 피크도 실제 수축에 대한 전문의 주석이 아닙니다.

초기 특징은 고정 목록이며 시험 결과를 보고 선택하지 않았습니다. 현재 목적은 실행 가능한 비교 기준 제공입니다.

## 온디바이스 범위

CNN ONNX는 고정 30분·4채널 입력과 가변 batch만 지원합니다. 변환 후 PyTorch와 ONNX Runtime CPU 출력을 검증합니다. `mobile_contract.json`과 `conversion_fixture.npz`로 Android/iOS의 입력 전처리·채널 순서·출력 일치를 먼저 확인하세요.

XGBoost는 네이티브 JSON으로 저장합니다. 모바일 앱에는 XGBoost 네이티브 추론 및 동일 특징 구현, 또는 지원되는 변환 경로가 추가로 필요합니다. 이 프로젝트는 XGBoost 모바일 패키징을 검증하지 않았습니다.

**PC의 추론 시간은 휴대폰 성능이 아닙니다.** 모바일 런타임·연산 지원·메모리·배터리·백그라운드 실행·BLE·통신 끊김·알림 지연을 아직 측정하지 않았습니다. INT8 양자화도 수행하지 않았습니다. Softmax 출력은 보정되지 않은 분류 점수이며 저산소증 발생 확률이나 응급 확률로 표시하면 안 됩니다.

## 연구 해석과 이용 조건

### 2026-10-13 첫 실행 결과

552건 중 최다 득표 동률 52건, 유효 전문가 5명 미만 1건, FHR 유효 비율 50% 미만 31건을 제외해 468건을 사용했습니다. 정상 190건, 의심 216건, 병적 62건입니다. 학습 280건·검증 94건·시험 94건으로 나눴습니다.

| 모델 | 시험 정확도 | Macro-F1 | 병적 클래스 재현율 |
|---|---:|---:|---:|
| 1D-CNN | 59.6% | 0.561 | 7/13 = 53.8% |
| XGBoost | 62.8% | 0.544 | 3/13 = 23.1% |

CNN 파라미터는 57,251개입니다. 최대 60 epoch 설정에서 검증 성능에 따라 21 epoch에서 종료했고 9 epoch 체크포인트를 선택했습니다. ONNX 파일은 231,033 bytes이며, CPU PyTorch와 ONNX의 검증 샘플 최대 점수 차이는 약 1.2e-7이었습니다. 이 결과를 보고 재튜닝하지 않았습니다. 시험의 병적 사례가 13건뿐이므로 모델 우열이나 임상 성능을 단정할 수 없습니다. 가정용 또는 응급 알림에 사용할 수준으로 검증된 모델이 아닙니다.

이 프로젝트는 동일 공개 데이터의 단일 홀드아웃 실험입니다. 결과가 높더라도 임상 안전성, 조기 경보 정확도, 가정용 적합성을 뜻하지 않습니다. 낮은 신호 품질·동률 제외에 따른 선택 편향을 기록하고, 전체 코호트에서 판독 보류율도 평가해야 합니다. 논문에는 신뢰구간, 기록 단위 교차검증, 라벨 집계 민감도 분석과 외부 데이터 검증을 추가하는 것이 좋습니다.

전문가 판독은 당시 FIGO 기준에 따른 분만 중 평가입니다. 현재 산전 NST 기준과 동일하다고 가정하지 않습니다. 3분류에는 순서가 있지만 현재 모델은 일반적인 다중분류이며 순서형 손실을 적용하지 않았습니다.

원본 및 전문가 주석의 이용 조건을 별도로 확인하세요. 전문가 주석 페이지는 **비상업적 이용 및 지정 논문 인용**을 요구합니다. 제품 개발과 연결되는 이용은 제공자에게 확인해야 합니다. 생성된 데이터 캐시·모델·검증용 파형은 `.gitignore` 처리했으며 자동 재배포하지 않습니다.

### 출처

- 파형: https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/
- 주석 정의 및 조건: https://people.ciirc.cvut.cz/~spilkjir/data.html
- 주석 CSV: https://people.ciirc.cvut.cz/~spilkjir/files/ExpertAnnCTU-UHB-CTG_20150203.csv
- 헤더 정의: https://github.com/jirispilka/CTG-database-2014
- Chudáček et al. (2014), *Open access intrapartum CTG database*. https://doi.org/10.1186/1471-2393-14-16
- Hruban et al. (2015), *Agreement on intrapartum cardiotocogram recordings between expert obstetricians*. https://doi.org/10.1111/jep.12368
