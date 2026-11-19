# 학습 결과·모델 별도 백업

2026-11-19 조사 기준: **10,778개 파일, 40.913GiB**. 소스 코드 Git 묶음과 작업 여유 공간을 고려해 **여유 공간 50GB 이상**인 외장 디스크 또는 다른 저장 장치를 권장합니다.

현재 C:의 여유 공간은 전체 사본을 담기에 부족합니다. 아직 전체 백업 사본은 생성하지 않았습니다. `backup-inventory.local.json`은 파일 목록이며 백업 완료 표시가 아닙니다.

## 포함 범위

| 자료 | 백업 위치 |
| --- | --- |
| `ctg_ml/runs/`의 모델·설정·평가표·보고서·로그 | `project/ctg_ml/runs/` |
| `ctg_ml/artifacts/`의 전처리 자료 | `project/ctg_ml/artifacts/` |
| Git에서 제외된 `ctg_ml/reports/` 자료: 파형 데이터·이미지·ZIP·중간 산출물 | `project/ctg_ml/reports/` |
| 그 밖의 `ctg_ml/` 내부 제외된 모델·NPZ·실행 로그 | 원래 상대 경로 유지 |
| `ctg_ml/config.json`에 지정된 원본 CTU ZIP | `external/` |
| 현재 HEAD와 그 이전 커밋의 Git 관리 파일 | `source.bundle` |

가상환경, 설치 의존성, 캐시, 자격 증명 파일, `*.local.json`, 루트 `.ctg-*`의 제외된 발표 임시 자료는 백업하지 않습니다. 라이브러리는 기존 `requirements*.txt`로 별도 준비해야 하며, 이 도구는 전체 PC 이미지 백업이 아닙니다.

용량이 가장 큰 실행 폴더는 `tabiclv2_threeclass_gpu1_20261026`(약 25.8GiB), `tabiclv2_threeclass_gpu_20261026`(약 7.7GiB)입니다. 모델 중복 여부를 임의로 판단해 삭제하지 않습니다.

## 실행

Python 표준 라이브러리와 Git만 필요합니다. 학습·보고서 생성 등 대상 파일을 수정하는 작업을 먼저 종료하세요. 프로젝트 폴더에서 PowerShell을 열고 실행합니다. 아래 `E:`는 예시이므로 실제 백업 드라이브로 바꿉니다.

```powershell
python tools/backup_research.py inventory backup-inventory.local.json
python tools/backup_research.py create 'E:\CTG-backup\2026-11-19'
python tools/backup_research.py verify 'E:\CTG-backup\2026-11-19'
```

대상은 프로젝트 밖의 새 전용 폴더여야 합니다. 폴더 구조 그대로 복사하며, 각 사본의 SHA-256을 원본과 대조합니다. 전체 파일을 여러 번 읽으므로 41GiB 이상 데이터에서는 오래 걸릴 수 있습니다. 원본은 변경하거나 삭제하지 않습니다.

- `PLAN.json`: 이번 복사 계획. 이 파일만 있으면 완료된 백업이 아닙니다.
- `MANIFEST.json`: 모든 대상 파일과 소스 Git 묶음의 검증값. 전체 복사가 완료된 뒤에만 생성합니다.
- `COMPLETE`: 복사 및 사본 검증 완료 출력입니다.
- `VERIFIED`: 나중에 전체 사본을 다시 검사했을 때의 정상 출력입니다.

중단 후에는 같은 `create` 명령을 다시 실행할 수 있습니다. 기존 사본을 해시로 확인하여 재사용합니다. 원본 파일 목록·크기·수정 시각 또는 Git HEAD가 달라졌으면 새 날짜 폴더를 사용하세요. 파일시스템의 원자적 스냅샷 기능은 아니므로 진행 중 학습을 병행하지 않습니다.

다른 장치로 백업 폴더 전체를 옮긴 뒤에도 함께 복사된 `backup_research.py`로 검증할 수 있습니다.

```powershell
python 'E:\CTG-backup\2026-11-19\backup_research.py' verify 'E:\CTG-backup\2026-11-19'
```

## 복원

1. 먼저 위 `verify` 명령으로 모든 파일이 정상인지 확인합니다.
2. 새 복원 폴더를 만들고 `source.bundle`에서 소스를 복원합니다. 예:

```powershell
git init 'E:\CTG-restored'
git -C 'E:\CTG-restored' fetch 'E:\CTG-backup\2026-11-19\source.bundle' HEAD
git -C 'E:\CTG-restored' checkout -b restored FETCH_HEAD
```

3. 백업의 `project` 폴더 **안쪽 내용**을 새 복원 폴더에 복사합니다. `ctg_ml/runs`와 `ctg_ml/artifacts`가 원래 상대 위치에 있어야 합니다. 작업 중인 기존 프로젝트에 바로 덮어쓰지 마세요.
4. `external`의 CTU ZIP을 원하는 위치로 복사하고 `ctg_ml/config.json`의 `zip_path`를 맞춥니다. 일부 기존 스크립트의 절대 경로도 확인합니다.
5. Python 환경과 실험별 의존성을 준비합니다. 이 절차는 파일 복구이며 학습 결과의 재현이나 외부 검증을 보장하는 것은 아닙니다.

같은 C: 드라이브 안의 복사는 디스크 고장에 대비한 별도 백업이 아닙니다. 외장 드라이브나 별도 저장 장치에 보관하세요. 클라우드 동기화 폴더를 사용하는 경우 동기화 서비스의 업로드 완료는 별도로 확인해야 합니다.
