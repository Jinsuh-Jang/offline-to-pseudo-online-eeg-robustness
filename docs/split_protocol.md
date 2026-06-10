# Split Protocol

## Mental Task Labels

The binary tasks are:

```text
MA_vs_MS
MA_vs_WA
WA_vs_MS
```

The current public pipeline focuses on binary classification.

## Pseudo-online Splits

```text
Split0: train Day1 sessions 1/2/3 -> test Day1 sessions 4/5
Split1: train Day2 sessions 1/2/3 -> test Day2 sessions 4/5
Split2: train Day2 sessions 1/2/3 -> test Day3 sessions 4/5
Split3: train Day3 sessions 1/2/3 -> test Day3 sessions 6/7
Split4: train Day3 sessions 1/2/3 + Day2 sessions 1/2/3 -> test Day3 sessions 8/9
```

If a required training day is missing, the subject/task entry is skipped instead of silently using partial training data.

## Offline Day1CV

Day1CV ignores temporal order within Day1 and uses trial-level stratified 10-fold CV. This is an offline control condition and should not be interpreted as pseudo-online performance.

