from dancer_net.data import make_folds


def test_leakage_free_protocol_has_no_outer_test_overlap():
    for fold in make_folds(1331, seed=42, protocol="leakage-free"):
        assert set(fold.train).isdisjoint(fold.test)
        assert set(fold.val).isdisjoint(fold.test)


def test_legacy_protocol_matches_original_overlap_counts():
    observed = []
    for fold in make_folds(1331, seed=42, protocol="legacy"):
        observed.append(len(set(fold.train).intersection(fold.test)))
    assert observed == [174, 175, 199, 208, 202]
