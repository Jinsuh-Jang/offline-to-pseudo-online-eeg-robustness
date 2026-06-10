from eeg_benchmark.configs import BINARY_TASKS, get_model_spec, get_split_spec


def test_binary_tasks_are_three_pairwise_tasks():
    assert set(BINARY_TASKS) == {"MA_vs_MS", "MA_vs_WA", "WA_vs_MS"}


def test_split4_requires_two_training_days():
    split = get_split_spec("Split4")
    assert split.train_days == (3, 2)
    assert split.test_day == 3
    assert split.test_sessions == {8, 9}


def test_fblight18_model_alias_sets_n_bands():
    spec = get_model_spec("FBLightConvNet18band")
    assert spec.braindecode_name == "FBLightConvNet"
    assert spec.n_bands == 18

