from halo_analyzer.__main__ import resolve_classifier


def test_auto_uses_efficientat_on_cuda():
    """CLAP is opt-in: it lost to EfficientAT on Lvl_HaloTest (recall, azimuth error and latency)."""
    assert resolve_classifier("auto", "cuda") == "head_efficientat_mn10_game"


def test_auto_uses_efficientat_on_cpu():
    assert resolve_classifier("auto", "cpu") == "head_efficientat_mn10_game"


def test_explicit_classifier_is_not_rewritten():
    assert resolve_classifier("head_clap_general_game", "cuda") == "head_clap_general_game"
