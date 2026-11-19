# 임산부 AI · CTG 연구 작업 모음

CTU-UHB 태아심박수(FHR)·자궁수축(UC) 기록과 전문가 판독을 이용한 분류 연구, 오류 분석, 시각화 및 의료진 협의용 발표자료를 정리한 저장소입니다.

## 지금까지 진행한 작업

| 분야 | 작업 내용 | 위치 |
| --- | --- | --- |
| 데이터·판독 정리 | 전문가별 판독, 반복 판독, 다수결·과반수 라벨 집계와 파형 예시 | `count_expert_labels.py`, `expert_label_counts.json`, `ctg_examples.py` |
| 학습 파이프라인 | 전처리, 품질 기준, 특징 추출, 데이터 분할, CNN·XGBoost | `ctg_ml/ctg/`, `ctg_ml/run.py` |
| 모델 비교 | 이진·3분류, 계층 분류, 시간 특징, 이미지·수치 결합, 고해상도, PatchTST, TabICL, 자기지도학습 | `ctg_ml/train_*.py`, `ctg_ml/evaluate_*.py`, `ctg_ml/search_*.py` |
| 검증·오류 분석 | 교차검증, 반복 분할, 결측·UC 품질, 전문가 일치도, 오탐·병적 누락 분석 | `ctg_ml/audit_*.py`, `ctg_ml/test_*.py`, `ctg_ml/tests/` |
| 설명·보고 | 전체 파형 뷰어, 실제 사례, 5분 스트리밍 및 구간 분석, 발표용 그래프 | `ctg_ml/report_*.py`, `ctg_ml/reports/` |
| 발표·협의 | 연구 진행 보고, 실험 비교, 의료진 질문·협의 자료 및 생성 스크립트 | `presentations/`, `output/`, `.ctg-*/` |
| 하드웨어 검토 | 검토용 이미지 자료 | `hardware_review/` |

## 실행 안내

상세 실행 방법과 기존 평가 결과는 [CTG 연구 README](ctg_ml/README.md), PatchTST 실험은 [실험 안내](ctg_ml/PATCHTST_EXPERIMENT.md)를 참조하세요.

1. Python 환경과 `ctg_ml/requirements*.txt`의 실험별 의존성을 준비합니다.
2. 원본 CTU 데이터 ZIP을 별도로 준비하고 `ctg_ml/config.json`의 경로를 확인합니다. 기본 원본 경로는 사용자 Downloads 폴더입니다.
3. `ctg_ml/README.md`의 전처리·실험 순서를 따릅니다. 일부 실험은 이전 실행의 전처리 자료나 모델 결과가 필요합니다.
4. Windows 학습 진입점은 `ctg_ml/Train-Binary.cmd`, `Train-CV-Live.cmd`, `Train-Hybrid.cmd`, `Train-HighRes.cmd` 등입니다.

일부 기존 스크립트는 작성 당시 PC의 절대 경로를 사용합니다. 다른 컴퓨터에서는 해당 경로와 외부 도구를 확인해야 합니다.

## Git 보관 범위

Git에서 제외된 학습 결과·모델의 별도 백업 방법은 [백업 및 복원 안내](BACKUP.md)를 참조하세요. `tools/backup_research.py`로 목록 작성, 외부 저장소 복사, SHA-256 검증을 실행할 수 있습니다.

2026-11-18 현재 작업을 분야별 초기 커밋으로 정리했습니다. 커밋 순서는 과거 실제 개발 순서를 재구성한 것이 아니라 현재 파일의 분류 순서입니다.

- 코드, 설정, 테스트, 판독 집계, 보고서, 발표 최종 산출물 및 발표 생성 스크립트를 보관합니다.
- 가상환경, 학습 실행 폴더(`ctg_ml/runs/`), 전처리 산출물(`ctg_ml/artifacts/`), 모델 파일, 압축파일, 실행 로그와 발표 임시 파일은 `.gitignore`로 제외합니다. 파일 자체는 삭제하지 않습니다.
- 전체 552건 파형 뷰어의 대용량 `data/`·`images/`는 로컬 보관합니다. Git만 복제하면 전체 파형 뷰어가 완전하게 동작하지 않으며 `ctg_ml/export_all_traces.py`의 입력·출력 설정을 확인해 다시 생성해야 합니다.
- 기존 연구 README가 링크하는 `runs/` 보고서·모델은 별도 로컬 자료입니다. Git 저장소만으로 전체 실험 결과가 백업되는 것은 아닙니다.
- 원본 데이터와 인용 논문의 이용 조건은 각 출처를 따릅니다. 이 저장소 정리가 별도의 재배포 허가를 의미하지 않습니다.

## 결과를 읽을 때

모델·라벨 정책·분할·평가 단위가 다른 실험의 수치를 직접 비교하지 않습니다. 기존 보고서에 기록된 점수는 해당 실험의 결과이며, 이번 Git 정리에서 학습이나 성능 평가를 재실행한 것은 아닙니다. 외부 병원 데이터 검증 및 임상 사용 가능성을 입증하는 자료로 해석하지 않습니다.
