# Offline-to-Pseudo-Online EEG Model Robustness

이 저장소는 EEG mental task 분류에서 offline 조건과 pseudo-online 조건 사이의 성능 차이를 분석하기 위한 Braindecode 기반 연구 파이프라인이다.

핵심 연구 질문은 다음과 같다.

> Offline Day 1 교차검증 조건에서 잘 동작하는 딥러닝 모델이 시간 순서가 분리된 pseudo-online EEG 평가에서도 강건하게 유지되는가?

이 코드는 단발성 실험 스크립트 모음이 아니라 재사용 가능한 연구 패키지를 목표로 한다. 피험자 단위 학습, day/session 기반 pseudo-online split, Day 1 offline 10-fold CV, early stopping, augmentation sweep, JSON 결과 저장, 요약표 생성, 논문용 figure 생성을 지원한다.

## 평가 프로토콜

### Pseudo-online Split

| Split | 학습 데이터 | 테스트 데이터 | 목적 |
|---|---|---|---|
| Split0 | Day 1 session 1/2/3 | Day 1 session 4/5 | 같은 날짜 내 후반 session 예측 |
| Split1 | Day 2 session 1/2/3 | Day 2 session 4/5 | 같은 날짜 내 후반 session 예측 |
| Split2 | Day 2 session 1/2/3 | Day 3 session 4/5 | 날짜가 바뀐 조건 |
| Split3 | Day 3 session 1/2/3 | Day 3 session 6/7 | 같은 날짜 내 더 늦은 session 예측 |
| Split4 | Day 3 session 1/2/3 + Day 2 session 1/2/3 | Day 3 session 8/9 | 여러 날짜 학습 후 후반 session 예측 |

### Offline Control

`Day1CV`는 Day 1의 session 1/2/3/4/5 전체를 사용한 trial-level stratified 10-fold CV이다.

대략적인 fold 비율은 다음과 같다.

- Train: 81%
- Validation: 9%
- Test: 10%

이 조건은 pseudo-online 성능이 아니라 offline 비교군이다.

## 학습 설정

기본 학습 설정은 다음과 같다.

| 항목 | 값 |
|---|---:|
| 최대 epoch | 500 |
| Early stopping patience | 100 |
| 최소 epoch | 1 |
| Validation 비율 | 0.10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 32 |
| Best epoch 기준 | Validation loss 최소 epoch |

각 실험은 다음 정보를 저장한다.

- Test accuracy
- Test loss
- Best epoch
- Best validation loss
- Train/validation/test 표본 수
- 전체 학습 history
- 선택적 learning curve

## 설치

다음 순서로 설치한다.

- `git clone <repo-url>`
- `cd offline-to-pseudo-online-eeg-robustness`
- `python -m venv .venv`
- Windows 기준 `.venv\Scripts\activate`
- `pip install -e .`

CUDA 환경을 사용하는 경우 PyTorch는 사용 중인 CUDA 버전에 맞게 먼저 설치하는 것이 좋다.

## 데이터 구조

전처리된 데이터는 다음 경로에 배치한다.

- `data/preprocessed/{SUBJECT}/{DAY}Day/day_epochs.npz`

각 `.npz` 파일에는 최소한 다음 항목이 필요하다.

- `epochs`
- `label_names`
- `session_ids`
- `channels`
- `target_fs`

원본 EEG 데이터, 대용량 전처리 데이터, 모델 가중치는 GitHub에 직접 올리지 않는 것을 원칙으로 한다. 로컬 데이터는 git에서 제외된 `data/` 아래에 둔다.

## 실행 방법

설정 파일 기반 학습:

- `python src/train.py --config configs/train.yaml`

저장된 checkpoint 평가:

- `python src/evaluate.py --checkpoint path/to/checkpoint.pt`

Checkpoint에는 모델명, split, subject, task, sampling frequency, model kwargs 등의 metadata가 저장된다. `evaluate.py`는 이 정보를 이용해 held-out test split을 다시 구성하고 평가한다.

## 모듈 직접 실행

Pseudo-online split 실행:

- `python -m eeg_benchmark.run_split --model FBLightConvNet18band --split Split1 --save-checkpoints`

Day 1 offline 10-fold CV 실행:

- `python -m eeg_benchmark.run_day1_cv --model EEGSimpleConv`

Trial-wise exponential moving standardization 사용:

- `python -m eeg_benchmark.run_split --model FBCNet --split Split2 --normalization trial_ema`

Data augmentation 적용:

- `python -m eeg_benchmark.run_split --model EEGSimpleConv --split Split1 --augmentation FTSurrogate`

중단된 실험 이어서 실행:

- `python -m eeg_benchmark.run_split --model IFNet --split Split3 --append-existing`

## 코드 구조

| 경로 | 역할 |
|---|---|
| `configs/` | 실험 설정 예시 |
| `data/` | 로컬 데이터 위치, git 제외 |
| `docs/` | 프로토콜 및 설계 문서 |
| `results/` | 공유 가능한 요약표와 figure |
| `scripts/` | 결과 정리 및 figure 생성 스크립트 |
| `src/eeg_benchmark/` | 실제 파이프라인 코드 |
| `tests/` | 간단한 검증 코드 |

## 누수 방지 원칙

Augmentation은 학습 loader에만 적용한다.

| 데이터 구간 | 처리 방식 |
|---|---|
| Train | `AugmentedDataLoader` 사용 |
| Validation | augmentation 없는 validation split |
| Test | augmentation 없는 held-out `x_test` 직접 평가 |

따라서 augmentation된 sample이 validation 또는 test set에 들어가는 구조가 아니다.

## 연구 흐름

1. EEG trial 데이터를 subject/day/session 단위로 전처리한다.
2. Split0~4로 pseudo-online 조건을 구성한다.
3. Day1CV를 offline 비교군으로 구성한다.
4. Braindecode 모델을 동일한 학습 조건으로 학습한다.
5. Validation loss 기준 best epoch을 선택한다.
6. Held-out test accuracy/loss를 저장한다.
7. 모델별 성능, offline 대비 성능 감소, augmentation 효과를 분석한다.

이 저장소의 목적은 단순한 성능 숫자 제시가 아니라, 시간 순서가 반영된 EEG 모델 평가 설계와 재현 가능한 실험 파이프라인을 보여주는 것이다.
