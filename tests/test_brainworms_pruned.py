import brain_worms as bw


def test_only_curator_worm_remains():
    assert set(bw._WORM_CYCLES.keys()) == {"knowledge_curator"}
    assert set(bw._worm_enabled.keys()) == {"knowledge_curator"}
    assert set(bw._worm_intervals.keys()) == {"knowledge_curator"}


def test_dead_worm_cycle_fns_removed():
    assert not hasattr(bw, "reminder_worm_cycle")
    assert not hasattr(bw, "pattern_worm_cycle")
    assert not hasattr(bw, "meta_worm_cycle")


def test_curator_worm_cycle_kept():
    assert hasattr(bw, "knowledge_curator_worm_cycle")
