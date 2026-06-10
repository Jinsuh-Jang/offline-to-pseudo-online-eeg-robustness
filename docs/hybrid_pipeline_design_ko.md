# Hybrid Pipeline Design

이 문서는 `src/eeg_benchmark` 패키지의 동작 흐름을 연구 프로토콜 기준으로 설명합니다.

## 설계 의도

기존 실험 코드는 여러 모델과 split을 반복 실행하면서 빠르게 확장된 형태였습니다. 이 패키지는 그중 핵심 로직을 다음 목표에 맞춰 정리한 것입니다.

- Braindecode 모델을 직접 사용할 수 있을 것
- pseudo-online split과 Day1 offline CV를 같은 인터페이스로 실행할 수 있을 것
- test accuracy, test loss, best epoch, 표본 수, learning curve를 일관된 schema로 저장할 것
- augmentation, normalization, optimizer를 실험 인자로 쉽게 바꿀 수 있을 것
- 중단된 실험을 `--append-existing`으로 이어서 실행할 수 있을 것

## 주요 모듈

```text
configs.py        모델, task, split, 학습 기본값
data.py           npz 로딩, task 구성, session/day split
normalization.py  train z-score, trial EMA, no normalization
models.py         Braindecode 모델 생성
trainer.py        EEGClassifier 학습, early stopping, test 평가
reports.py        JSON 저장, summary, learning curve
run_split.py      Split0~4 pseudo-online 실행
run_day1_cv.py    Day1 trial-level stratified 10-fold CV 실행
```

## Pseudo-online 실행 흐름

```text
run_split.py
-> split 설정 로드
-> subject/task 반복
-> make_pseudo_online_split()
-> train 후보와 held-out test 분리
-> train 후보에서 validation 10% 분리
-> normalization 적용
-> Braindecode Dataset 생성
-> EEGClassifier 학습
-> validation loss 최저 epoch 선택
-> best weight 복원
-> held-out test 평가
-> JSON 저장
```

## Day1CV 실행 흐름

```text
run_day1_cv.py
-> Day1 session 1~5 전체 로드
-> task별 trial 선택
-> StratifiedKFold(10)
-> 각 fold에서 train/valid/test 구성
-> validation loss 기준 best epoch 선택
-> fold별 test 평가
-> subject/task 평균 저장
```

## Augmentation 적용 위치

augmentation은 `trainer.py`에서 train iterator에만 적용됩니다.

```text
iterator_train = AugmentedDataLoader
iterator_train__transforms = augmentation
```

validation은 `predefined_split(ds_valid)`로 전달되고, test는 `evaluate_with_logits()`에서 원본 `x_test`를 직접 평가합니다. 따라서 augmentation이 test에 적용되는 구조가 아닙니다.

## Test loss 계산

test loss는 logits 기반 `CrossEntropyLoss`로 계산합니다. 이는 training loss와 같은 기준이므로, softmax 이후 확률을 다시 loss에 넣는 방식보다 해석이 안정적입니다.

## 현재 한계

- YAML config를 읽는 full runner는 아직 최소화되어 있습니다. 현재는 CLI 인자로 직접 설정합니다.
- 대규모 benchmark orchestration은 별도 script로 구성하는 편이 좋습니다.
- augmentation별 최적 강도는 아직 탐색 대상입니다.

