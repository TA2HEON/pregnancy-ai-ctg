# PatchTST 추가 비교 실험 — 2026-10-13

Hugging Face Transformers 4.57.1의 `PatchTSTForClassification`을 실제 사용했습니다. **외부 사전학습 가중치 없이 무작위 초기화 후 학습한 소형 분류 모델**입니다. 2026년 CTG 사전학습 논문의 재현이나 PRISM-CTG를 실행한 결과가 아닙니다. PatchTST 자체는 ICLR 2023 모델입니다.

## 선택 근거와 공개 가중치 확인

- [PatchTST 공식 저장소](https://github.com/yuqinie98/PatchTST): 파형을 패치로 나누고 채널 간 임베딩·Transformer 가중치를 공유하는 구조.
- [Hugging Face 분류 구현](https://huggingface.co/docs/transformers/model_doc/patchtst): 검증 가능한 라이브러리 구현을 직접 사용.
- [2026년 CTG PatchTST 연구](https://arxiv.org/html/2601.06149v1): 확인한 본문의 가중치·코드 링크는 `https://github.com/[repository]`라는 임시 주소였습니다. 해당 연구의 가중치를 확보하거나 사용하지 않았습니다.
- [PRISM-CTG 저장소](https://github.com/sfwon17/Prism-CTG): 확인 당시 사전학습 가중치 링크 추후 공개 안내가 있었습니다.

## 실험 조건

기존 `dataset.npz`를 그대로 사용했습니다. 데이터 해시와 원본 해시를 확인한 뒤 학습했으며, 훈련 280건·검증 94건·시험 94건과 전문가 3분류 정답은 기존 두 모델과 같습니다. pH·출생 정보·전문가 투표 수는 모델 입력이 아닙니다.

- 입력: 4 Hz, 30분, FHR·UC·두 유효 마스크. 기존 고정 정규화 유지.
- 패치: 120표본(30초), 간격 60표본(15초), 총 119개. 다운샘플링 없음.
- Transformer: 2층, 임베딩 64, attention head 4개, FFN 128, 채널 attention 활성화.
- 내부 자동 scaling 없음. 유효 마스크는 별도 입력 채널이면서 라이브러리 observed mask로도 전달.
- 클래스 가중치: 훈련 집합에서만 계산.
- AdamW, 학습률 0.0003, weight decay 0.01, dropout 0.2, batch 16.
- 최대 60 epoch, 검증 Macro-F1 우선 및 log-loss 동률 해소, patience 12.
- 60 epoch 학습 후 검증에서 선택된 51 epoch 체크포인트로 시험 세트를 한 번 평가.
- 설정은 시험 평가 전에 `experiment_plan.json`에 저장. 시험 결과 확인 후 재튜닝 없음.

## 동일 시험 94건 결과

| 모델 | 정확도 | Macro-F1 | 병적 13건 중 정답 | 병적 아닌 81건을 병적으로 분류 |
|---|---:|---:|---:|---:|
| 1D-CNN | 59.6% | 0.561 | 7건 (53.8%) | 18건 |
| XGBoost | 62.8% | 0.544 | 3건 (23.1%) | 4건 |
| PatchTST | 55.3% | 0.509 | 5건 (38.5%) | 11건 |

마지막 열은 전문가 라벨에 대한 분류 오탐이며, 실제 임상 경보 횟수가 아닙니다. 모두 최대 점수 클래스를 택했으며 경보 임계값을 조정하지 않았습니다.

이번 PatchTST 설정은 CNN보다 성능이 낮았습니다. 데이터 규모·사전학습 부재·구조·학습 설정 중 무엇 때문인지는 이 실험만으로 분리할 수 없습니다. Transformer 전체가 CTG에 부적합하다고 결론 내릴 수도 없습니다. 동일 시험 집합을 여러 모델 비교에 사용했으므로 이 결과는 탐색적 비교이며, 최종 모델 선택 이후 별도 외부 검증이 필요합니다.

## 실행

기존 `.venv-ctg`에 Transformers 4.57.1이 설치되어 있음을 확인했습니다. 새 환경에서는 `requirements-patchtst.txt`를 설치하세요. 아래 명령은 `ctg_ml` 폴더 기준입니다.

```powershell
# 세 모델의 저장된 결과 비교
& '..\.venv-ctg\Scripts\python.exe' run.py compare

# 저장된 PatchTST의 ONNX 예측
& '..\.venv-ctg\Scripts\python.exe' run.py predict --model patchtst --record 1004

# 별도 폴더로 새 실험 (기존 모델 보존)
& .\Train.ps1 -Model patchtst

# 핵심 검증
& '..\.venv-ctg\Scripts\python.exe' -m unittest discover -s tests -v
```

결과는 `runs/step2_plurality_seed42/patchtst/`의 `metrics.json`, `test_predictions.csv`, `run_metadata.json`, `history.csv`, `model.pt`에 있습니다. 비교표는 상위 폴더의 `comparison.json`입니다.

ONNX 변환 시 라이브러리의 `unfold`를 동일한 패치 순서의 Gather로 치환합니다. 학습 가중치는 바꾸지 않으며 패치 순서, 원래 모델 출력, ONNX 출력 일치를 검증합니다. `mobile_contract.json`은 검증 성공 후 생성됩니다. PC 검증이며 실제 휴대폰 실행이나 가정용 임상 경보를 검증한 것은 아닙니다.

이번 실행에서 ONNX 변환·실행에 성공했습니다. 파일 크기는 536,062 bytes이고 검증 배치 1·4에서 PyTorch 대비 최대 점수 차이는 약 2.7e-7이었습니다. 저장한 ONNX 모델로 실제 기록 1004의 예측도 확인했습니다. 단위 검증 12개가 통과했습니다.
