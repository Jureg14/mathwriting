import dataclasses

import pytest

from mathwriting_ctc.config import DERIVED, SMOKE_PRESET, Config, ConfigError, coerce


def test_full_defaults_match_the_legacy_recipe():
    c = Config.build("full", n_gpu=1)
    assert (c.D_MODEL, c.N_HEADS, c.N_LAYERS, c.D_FF) == (512, 8, 11, 2048)
    assert (c.HZ, c.MAX_POINTS, c.GAP_CLIP, c.FEATURES_V2) == (50, 1200, 6.9088, 8)
    assert (c.LR, c.GRAD_CLIP, c.WARMUP_STEPS, c.MAX_EPOCHS) == (4e-4, 2.0, 1000, 8)
    assert (c.BATCH_SIZE, c.GRAD_ACCUM, c.N_GPU) == (16, 2, 1)


def test_smoke_preset_is_the_legacy_block():
    c = Config.build("smoke", n_gpu=1)
    for k, v in SMOKE_PRESET.items():
        assert getattr(c, k) == v, k
    assert c.smoke and c.dataset_name == "mathwriting-2024-excerpt"


@pytest.mark.parametrize("n_gpu,multi,expected", [
    (1, True, (16, 2, 1)),    # one T4
    (2, True, (32, 1, 2)),    # Kaggle T4 x2 — same effective batch, same recipe
    (2, False, (16, 2, 1)),   # MULTI_GPU=False pins GPU 0
    (4, True, (32, 1, 4)),
    (0, True, (16, 2, 1)),    # CPU
])
def test_batching_derivation(n_gpu, multi, expected):
    c = Config.build("full", [("MULTI_GPU", str(multi))], n_gpu=n_gpu)
    assert (c.BATCH_SIZE, c.GRAD_ACCUM, c.N_GPU) == expected
    assert c.BATCH_SIZE * c.GRAD_ACCUM == c.EFFECTIVE_BATCH


def test_batching_picks_the_largest_divisor_under_the_cap():
    # cap 12 does not divide 32 -> fall back to 8, not 12 (legacy behaviour)
    c = Config.build("full", [("PER_GPU_BATCH", "12")], n_gpu=1)
    assert (c.BATCH_SIZE, c.GRAD_ACCUM) == (8, 4)


def test_smoke_on_two_gpus_exercises_no_accumulation():
    c = Config.build("smoke", n_gpu=2)
    assert (c.BATCH_SIZE, c.GRAD_ACCUM) == (16, 1)


def test_overrides_win_over_the_preset():
    c = Config.build("smoke", [("MAX_EPOCHS", "3"), ("AUG", "off")], n_gpu=1)
    assert c.MAX_EPOCHS == 3 and c.AUG is False


@pytest.mark.parametrize("key", DERIVED)
def test_derived_keys_are_rejected(key):
    with pytest.raises(ConfigError, match="derived"):
        coerce(key, "4")


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="unknown config key"):
        coerce("NOPE", "1")


@pytest.mark.parametrize("key,raw,want", [
    ("AUG", "False", False), ("AUG", "on", True),
    ("MAX_EPOCHS", "3", 3), ("LR", "1e-3", 1e-3),
    ("TRAIN_LIMIT", "2000", 2000), ("TRAIN_LIMIT", "none", None),
    ("OVERSAMPLE_JSON", "null", None),
    ("LAT_POINTS", "[50, 300]", (50, 300)),
    ("HF_REPO_ID", "me/model", "me/model"),
])
def test_coercion(key, raw, want):
    assert coerce(key, raw) == want


def test_bool_coercion_rejects_junk():
    with pytest.raises(ConfigError):
        coerce("AUG", "maybe")


@pytest.mark.parametrize("bad", [
    {"D_MODEL": 100, "N_HEADS": 8},        # not divisible
    {"FEATURES_V2": 3},                    # v2 layout is fixed
    {"MAX_EPOCHS": 0},
    {"AUG_PROB": 1.5},
    {"DECODE_GRAMMAR": "v3"},
    {"DECODE_BLANK_THRESH": 0.0},
    {"MAX_POINTS": 1},
])
def test_validation(bad):
    with pytest.raises(ConfigError):
        Config(**bad)


def test_config_is_frozen():
    c = Config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.LR = 1.0


def test_roundtrip_and_provenance():
    c = Config.build("smoke", n_gpu=2)
    assert Config(**c.to_dict()) == c
    assert c.recipe()["EFFECTIVE_BATCH"] == 16
    assert "N_GPU" not in c.recipe()          # 1 <-> 2 GPU moves must stay resumable


def test_python_and_js_decoder_settings_cannot_drift():
    c = Config.build("full", [("DECODE_STACK_PEN", "1.5")])
    py, js = c.decode_kwargs(), c.js_decode_config()
    assert py["stack_pen"] == js["stackPen"] == 1.5
    assert py["blank_thresh"] == js["blankThresh"]
    assert py["max_depth"] == js["maxDepth"]