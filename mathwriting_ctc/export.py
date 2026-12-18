"""ONNX export — legacy §22. dynamo exporter, dynamic batch/time, self-contained file,
int8 with MatMul/Gemm-only quantisation (the Conv frontend stays fp32).

P3 (v0.65.0), preserved verbatim: quantising the convs too cost ~26 exact points on
the 300-sample bench (31.0% -> 58.0% for the fixed graph). `op_types_to_quantize`
IS the fix — do not "simplify" it away.
"""

from __future__ import annotations

import inspect
import time
from pathlib import Path

import numpy as np
import torch

from .data.dataset import collate  # noqa: F401  (re-exported for stages)
from .data.preprocess import PAD_CH
from .decode import greedy_decode_batch
from .model import ctc_input_lengths

FP32_NAME = "mathwriting_ctc_fp32.onnx"
INT8_NAME = "mathwriting_ctc_int8.onnx"
#: what the browser app depends on: batch=1 with any point count ~10..MAX_POINTS, plus batched
PROBE_SHAPES = ((1, 24), (1, 96), (2, 64))


def require_dynamo() -> None:
    if "dynamo" not in inspect.signature(torch.onnx.export).parameters:
        raise RuntimeError(
            f"torch {torch.__version__} has no dynamo ONNX exporter — use torch >= 2.6 "
            "(Colab's default image is fine). Older TorchScript-tracer exports silently "
            "bake the trace-time length into the graph and break in the browser.")


def merge_external_data(onnx_path: Path) -> bool:
    """The dynamo exporter may write weights to a side file (<name>.onnx.data), leaving a
    ~1 MB graph. Merge them back so the .onnx is ONE self-contained file (what Drive copy,
    HF and onnxruntime-web expect). Returns True if a merge happened."""
    import onnx

    side = Path(str(onnx_path) + ".data")
    if not side.exists():
        return False
    m = onnx.load(str(onnx_path))                      # resolves the side file
    onnx.save_model(m, str(onnx_path), save_as_external_data=False)
    del m
    side.unlink()
    return True


def make_session(path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _probe_x(b: int, t: int, features: int) -> np.ndarray:
    x = np.random.randn(b, t, features).astype(np.float32)
    x[:, :, PAD_CH] = 1.0                              # valid channel: no padding
    return x


def dynamic_shape_probes(sess, cfg, shapes) -> list[dict]:
    """Every probe must succeed AND the output time dim must be ceil(T / FRONTEND_STRIDE).
    A graph with fixed shapes would pass the export and fail in the browser."""
    name = sess.get_inputs()[0].name
    out = []
    for b, t in shapes:
        y = sess.run(None, {name: _probe_x(b, t, cfg.FEATURES_V2)})[0]
        want = (b, -(-t // cfg.FRONTEND_STRIDE))
        assert y.shape[:2] == want, (
            f"output {y.shape} does not track input ({b}, {t}) as "
            f"[b, ceil(t/{cfg.FRONTEND_STRIDE})] — graph has fixed shapes")
        out.append(dict(batch=b, time=t, frames=int(y.shape[1])))
    return out


def bench_latency(sess, x: np.ndarray, runs: int = 20) -> float:
    name = sess.get_inputs()[0].name
    for _ in range(3):
        sess.run(None, {name: x})
    t0 = time.time()
    for _ in range(runs):
        sess.run(None, {name: x})
    return (time.time() - t0) / runs * 1000


def latency_table(sess, cfg, points=(50, 150, 300, 600, 1200), runs: int = 15) -> dict:
    """Per-ink-length batch-1 latency, batch 1: {points: {'median': ms, 'p95': ms}}.
    Consumed by the report stage (metrics.json `latency_ms_batch1`) and the model card."""
    name = sess.get_inputs()[0].name
    out = {}
    for t in points:
        x = _probe_x(1, int(t), cfg.FEATURES_V2)
        for _ in range(3):
            sess.run(None, {name: x})                       # warm-up
        times = []
        for _ in range(max(1, runs)):
            t0 = time.perf_counter()
            sess.run(None, {name: x})
            times.append((time.perf_counter() - t0) * 1000)
        out[int(t)] = dict(median=float(np.median(times)), p95=float(np.percentile(times, 95)))
    return out


def export_onnx(model, sample, cfg, out_dir: Path) -> dict:
    """model: plain module on CPU in eval mode; sample: one collated batch.
    Returns a machine-readable report (written to artifacts/export_report.json by the stage)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    require_dynamo()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32, int8 = out_dir / FP32_NAME, out_dir / INT8_NAME
    pts, sl, _, _ = sample

    torch.onnx.export(
        model, (pts,), str(fp32), dynamo=True,
        dynamic_shapes={"points": {0: torch.export.Dim("batch", min=1, max=64),
                                   1: torch.export.Dim("time", min=2, max=4096)}},
        input_names=["points"], output_names=["logits"], opset_version=18)
    merged = merge_external_data(fp32)
    if merged:
        print("merged external weights into", fp32)

    onnx.checker.check_model(onnx.load(str(fp32)))
    sess = make_session(fp32)
    with torch.no_grad():
        logits_torch = model(pts).numpy()
    logits_ort = sess.run(None, {"points": pts.numpy()})[0]
    diff = float(np.abs(logits_torch - logits_ort).max())
    print(f"parity torch vs ORT — max |Δlogit| = {diff:.2e}  (≈1e-4 or less is healthy)")
    if diff > 1e-4:
        print("WARNING: fp32 ONNX logits drift from PyTorch — check before publishing.")

    probes = dynamic_shape_probes(sess, cfg, PROBE_SHAPES + ((1, int(pts.shape[1])),))
    print(f"dynamic-shape probe: batch/time variations all OK "
          f"(frames = ceil(T/{cfg.FRONTEND_STRIDE})) — safe for the browser")

    sl_in = ctc_input_lengths(sl, cfg.FRONTEND_STRIDE)
    V = int(logits_torch.shape[-1])
    toks_torch = greedy_decode_batch(torch.from_numpy(logits_torch), sl_in, V)
    toks_ort = greedy_decode_batch(torch.from_numpy(logits_ort), sl_in, V)
    same_fp32 = toks_torch == toks_ort
    print("greedy decode identical:", same_fp32)

    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])
    sess8 = make_session(int8)
    logits_ort8 = sess8.run(None, {"points": pts.numpy()})[0]
    toks8 = greedy_decode_batch(torch.from_numpy(logits_ort8), sl_in, V)
    probes8 = dynamic_shape_probes(sess8, cfg, ((1, 24), (1, 96)))   # int8 keeps dynamic shapes too
    print("int8 dynamic-shape probe: OK")
    same_int8 = toks8 == toks_torch
    print("greedy decode identical after int8:", same_int8,
          "(a rare flip on near-tied argmaxes is normal after quantisation)")

    x4 = pts.numpy()
    report = dict(
        fp32=str(fp32), int8=str(int8),
        fp32_mb=fp32.stat().st_size / 1e6, int8_mb=int8.stat().st_size / 1e6,
        merged_external=merged, max_logit_diff=diff,
        greedy_identical_fp32=bool(same_fp32), greedy_identical_int8=bool(same_int8),
        probes=probes, probes_int8=probes8,
        latency_ms_batch_n=dict(fp32=bench_latency(sess, x4), int8=bench_latency(sess8, x4)),
        batch=int(x4.shape[0]))
    print(f"sizes : fp32 {report['fp32_mb']:.1f} MB | int8 {report['int8_mb']:.1f} MB")
    print(f"latency (native CPU, batch={report['batch']}): fp32 {report['latency_ms_batch_n']['fp32']:.0f} ms | "
          f"int8 {report['latency_ms_batch_n']['int8']:.0f} ms")
    return report