import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxruntime.quantization")

from mathwriting_ctc.config import Config
from mathwriting_ctc.data.dataset import InkDataset, collate
from mathwriting_ctc.export import FP32_NAME, INT8_NAME, export_onnx, require_dynamo
from mathwriting_ctc.model import CTCTransformer


@pytest.fixture(scope="module")
def tiny():
    if "dynamo" not in inspect.signature(torch.onnx.export).parameters:
        pytest.skip("no dynamo ONNX exporter in this torch build")
    cfg = Config.build("smoke", [("D_MODEL", "32"), ("N_HEADS", "2"),
                                 ("N_LAYERS", "1"), ("D_FF", "64")], n_gpu=1)
    vocab_size = 9
    model = CTCTransformer(cfg, vocab_size).eval()
    rng = np.random.default_rng(0)
    lens = [30, 24, 40, 18]
    flat = rng.standard_normal((sum(lens), 8)).astype(np.float16)
    flat[:, 7] = 1.0
    ds = InkDataset(flat, [["x"]] * 4, [[2]] * 4, lens)
    return cfg, model, collate([ds[i] for i in range(4)])


def test_export_is_self_contained_dynamic_and_faithful(tiny, tmp_path):
    cfg, model, sample = tiny
    torch.manual_seed(0)
    report = export_onnx(model, sample, cfg, tmp_path)

    fp32, int8 = tmp_path / FP32_NAME, tmp_path / INT8_NAME
    assert fp32.is_file() and int8.is_file()
    assert not (tmp_path / (FP32_NAME + ".data")).exists()       # side file merged
    assert report["merged_external"] in (True, False)

    from mathwriting_ctc.export import make_session
    sess = make_session(fp32)
    assert sess.get_inputs()[0].name == "points" and sess.get_outputs()[0].name == "logits"

    assert report["max_logit_diff"] < 1e-4                       # fp32 export is faithful on CPU
    assert report["greedy_identical_fp32"] is True
    # int8 may flip near-tied argmaxes (documented); shapes must not
    assert [p["frames"] for p in report["probes"]] == \
        [24 // 2, 96 // 2, 64 // 2, -(-int(sample[0].shape[1]) // cfg.FRONTEND_STRIDE)]
    assert all(p["frames"] == p["time"] // cfg.FRONTEND_STRIDE for p in report["probes_int8"])
    assert report["fp32_mb"] > 0 and report["int8_mb"] > 0 and report["int8_mb"] < report["fp32_mb"]


def test_require_dynamo_message_exists():
    require_dynamo()          # in CI torch >= 2.6: simply must not raise