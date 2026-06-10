# Leakage Checks

This pipeline separates training, validation, and test data before model fitting.

```text
1. Pseudo-online split or Day1CV fold creates train/test indices.
2. A stratified validation subset is sampled only from the training candidates.
3. Augmentation is attached only to the training iterator.
4. Validation is passed with skorch `predefined_split`.
5. Test loss and accuracy are computed by direct logits evaluation on held-out `x_test`.
```

The test set does not pass through `AugmentedDataLoader`.

Normalization modes should be interpreted carefully:

- `train_zscore`: train statistics are estimated from the training candidates and reused for validation/test.
- `trial_ema`: each trial is standardized independently with exponential moving standardization.
- `none`: no additional normalization is applied by the training script.

