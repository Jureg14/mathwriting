import pytest

torch = pytest.importorskip("torch")

from mathwriting_ctc.config import Config
from mathwriting_ctc.model import CTCTransformer, ctc_input_lengths


@pytest.fixture(scope="module")
def smoke_cfg():
    return Config.build("smoke", n_gpu=1)


def test_frame_contract_and_head_size(smoke_cfg):
    vocab_size = 37
    model = CTCTransformer(smoke_cfg, vocab_size).eval()
    pts = torch.randn(2, 17, smoke_cfg.FEATURES_V2)
    pts[:, :, 7] = 1.0
    with torch.no_grad():
        logits = model(pts)
    assert logits.shape == (2, 9, vocab_size)                 # ceil(17/2) frames
    assert model.head.out_features == vocab_size              # blank already in vocab: no +1
    assert int(logits.argmax(-1).max()) < vocab_size


def test_padding_mask_tracks_lengths(smoke_cfg):
    model = CTCTransformer(smoke_cfg, 12).eval()
    pts = torch.zeros(2, 24, smoke_cfg.FEATURES_V2)
    pts[:, :, 7] = 1.0
    pts[1, 10:, 7] = 0.0                                      # sample 1 has 10 valid points
    with torch.no_grad():
        logits = model(pts)
    assert logits.shape[1] == int(ctc_input_lengths(torch.tensor([24]), 2))
    assert torch.isfinite(logits).all()


def test_ctc_input_lengths_formula():
    sl = torch.tensor([1, 2, 3, 4, 1200])
    assert ctc_input_lengths(sl, 2).tolist() == [1, 1, 2, 2, 600]