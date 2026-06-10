# Research Pipeline Overview

본 연구 파이프라인은 EEG mental task 분류에서 pseudo-online 환경에 적합한 모델을 찾기 위해 구성되었습니다.

## 핵심 아이디어

Offline cross-validation은 전체 trial을 섞어서 평가하므로 모델의 잠재 성능을 보여줍니다. 반면 pseudo-online split은 실제 시간 순서에 가까운 조건에서 후반 session 또는 다른 day의 성능을 평가합니다.

따라서 본 파이프라인은 두 조건을 함께 비교합니다.

```text
Day1CV: offline comparison
Split0~4: pseudo-online evaluation
```

## 전체 흐름

```text
preprocessed npz
-> subject/task selection
-> split protocol
-> train/validation/test separation
-> normalization
-> optional training augmentation
-> Braindecode model training
-> validation-loss model selection
-> held-out test evaluation
-> JSON, checkpoint, figure outputs
```

## 주요 산출물

- subject/task-level JSON results
- optional model checkpoints
- learning curves
- model/split summary tables
- Day1CV 대비 pseudo-online 성능 감소 그래프
- augmentation sweep 그래프

## 실행 진입점

```bash
python src/train.py --config configs/train.yaml
python src/evaluate.py --checkpoint path/to/checkpoint.pt
```

세부 연구 프로토콜은 `docs/split_protocol.md`, 누수 방지 검토는 `docs/leakage_checks.md`를 참고합니다.
