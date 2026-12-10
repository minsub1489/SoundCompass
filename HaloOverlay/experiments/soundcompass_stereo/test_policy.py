from policy import DIRECT, DIRECTION_FIRST, ConfirmationGate, Policy, Tick, first_type


def trace(*rows):
    return [Tick(*row) for row in rows]


def test_direct_takes_the_first_tick_even_when_unsure():
    assert first_type(trace((10, "Gunshot", 0.4), (20, "Footstep", 0.9)), DIRECT) == (10, "Gunshot", 0.4)


def test_direction_first_waits_for_two_consecutive_ticks():
    rows = trace((10, "Gunshot", 0.8), (20, "Gunshot", 0.7), (30, "Footstep", 0.9))
    assert first_type(rows, DIRECTION_FIRST) == (20, "Gunshot", 0.7)


def test_a_low_confidence_tick_resets_the_streak():
    rows = trace((10, "Gunshot", 0.8), (20, "Gunshot", 0.5), (30, "Gunshot", 0.8), (40, "Gunshot", 0.8))
    assert first_type(rows, DIRECTION_FIRST) == (40, "Gunshot", 0.8)


def test_a_label_change_resets_the_streak():
    rows = trace((10, "Gunshot", 0.8), (20, "Footstep", 0.8), (30, "Footstep", 0.8))
    assert first_type(rows, DIRECTION_FIRST) == (30, "Footstep", 0.8)


def test_no_confirmation_returns_none():
    rows = trace((10, "Gunshot", 0.8), (20, "Footstep", 0.8))
    assert first_type(rows, DIRECTION_FIRST) == (None, "", None)


def test_confirmation_gate_matches_first_type():
    rows = trace((10, "Gunshot", 0.8), (20, "Gunshot", 0.7), (30, "Footstep", 0.9))
    gate = ConfirmationGate(DIRECTION_FIRST)
    results = [gate.update(label, confidence) for _, label, confidence in rows]
    assert results == [None, ("Gunshot", 0.7), None]
    assert first_type(rows, DIRECTION_FIRST) == (20, "Gunshot", 0.7)


def test_confirmation_gate_reset():
    gate = ConfirmationGate(Policy(floor=0.5, streak=2))
    assert gate.update("Gunshot", 0.8) is None
    gate.reset()
    assert gate.update("Gunshot", 0.8) is None
    assert gate.update("Gunshot", 0.8) == ("Gunshot", 0.8)
