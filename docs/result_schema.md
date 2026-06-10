# Result Schema

Each processed subject/task entry is stored in JSON with the following core fields:

```text
status
subject
task
labels
seed
train_candidate_n
train_n
valid_n
test_n
test_acc
test_loss
best_epoch
best_val_loss
best_val_acc
epochs_ran
learning_curve
history
```

The summary table uses one row per model/split or one row per model/split/subject/task depending on the report.

