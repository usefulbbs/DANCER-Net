from dancer_net.data import make_folds


def test_folds_partition_each_sample_once_per_fold():
    all_ids = set(range(1331))
    for fold in make_folds(1331, seed=42):
        train, validation, test = map(set, (fold.train, fold.val, fold.test))
        assert train.isdisjoint(validation)
        assert train.isdisjoint(test)
        assert validation.isdisjoint(test)
        assert train | validation | test == all_ids
        assert len(train) == len(fold.train)
        assert len(validation) == len(fold.val)


def test_each_sample_is_tested_once_across_five_folds():
    folds = make_folds(1331, seed=42)
    assert [len(fold.test) for fold in folds] == [267, 266, 266, 266, 266]
    assert sorted(index for fold in folds for index in fold.test) == list(range(1331))
