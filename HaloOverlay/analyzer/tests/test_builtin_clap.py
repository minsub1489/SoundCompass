import pytest

pytest.importorskip("torch")


def test_builtin_clap_head_loads_and_scores_16_classes():
    import torch

    from halo_analyzer.models.head_clap_general_game import HEAD, head_model

    ck = torch.load(HEAD, map_location="cpu", weights_only=True)
    head = head_model(ck["dim"], len(ck["classes"]))
    head.load_state_dict(ck["state"])
    scores = torch.sigmoid(head(torch.zeros(1, ck["dim"], dtype=torch.float32)))[0]
    assert scores.shape == (16,)
    assert torch.isfinite(scores).all()
