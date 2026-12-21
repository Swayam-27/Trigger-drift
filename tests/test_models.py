"""Check that the quantized models really use the bit width we claim."""

import sys
from pathlib import Path

import keras
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import DriftedBatches, build_quant_mlp, set_integer_bits, set_overflow  # noqa: E402

BITS = [16, 12, 8, 6, 4, 3, 2]


def trained(bits, range_mode="max", input_range="feature"):
    """Tiny model trained for one epoch on made-up data."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1024, 16)).astype("float32")
    y = rng.integers(0, 5, size=1024)
    model = build_quant_mlp(bits, seed=0, range_mode=range_mode, input_range=input_range)
    model.fit(X, y, epochs=1, batch_size=256, verbose=0)
    set_integer_bits(model, X)
    return model, X


def widths(q):
    """Total width of a quantizer, sign bit included."""
    q = q.quantizer
    return np.asarray(q.k) + np.asarray(q.b)


@pytest.mark.parametrize("range_mode,input_range",
                         [("max", "feature"), ("max", "layer"), ("learned", "feature")])
@pytest.mark.parametrize("bits", BITS)
def test_width_is_fixed(bits, range_mode, input_range):
    model, X = trained(bits, range_mode, input_range)
    x = X
    for layer in model.layers:
        for q in (layer.iq, layer.kq, layer.bq):
            assert widths(q).max() <= bits
        assert np.all(widths(layer.iq) == bits)
        assert np.all(widths(layer.kq) == bits)
        # count the distinct values that actually come out of the quantizers
        qx = np.asarray(layer.iq(x))
        assert max(len(np.unique(c)) for c in qx.T) <= 2**bits
        assert len(np.unique(np.asarray(layer.qkernel))) <= 2**bits
        x = np.asarray(layer(x))


@pytest.mark.parametrize("bits", [16, 3, 2])
def test_training_data_does_not_overflow(bits):
    model, X = trained(bits)
    q = model.layers[0].iq
    step = 2.0 ** -np.asarray(q.quantizer.f)
    assert np.all(np.abs(np.asarray(q(X)) - X) <= step / 2 + 1e-5)


def test_out_of_range_input_wraps():
    """Overflow must be visible: far past the range, the value wraps around."""
    model, _ = trained(6)
    q = model.layers[0].iq
    too_big = 2.0 ** np.asarray(q.quantizer.i).reshape(1, 16) * 1.25
    assert np.all(np.asarray(q(too_big.astype("float32"))) < 0)


def test_learned_range_clamps_outliers():
    model, _ = trained(6, "learned")
    q = model.layers[0].iq
    out = np.asarray(q(np.full((1, 16), 1000.0, dtype="float32")))
    np.testing.assert_allclose(out.ravel(), np.asarray(q.quantizer.max).ravel())


@pytest.mark.parametrize("range_mode", ["max", "learned"])
def test_save_and_reload_is_identical(tmp_path, range_mode):
    model, X = trained(4, range_mode)
    model.save(tmp_path / "m.keras")
    again = keras.models.load_model(tmp_path / "m.keras")
    np.testing.assert_array_equal(model.predict(X, verbose=0), again.predict(X, verbose=0))


@pytest.mark.parametrize("range_mode,native", [("max", "wrap"), ("learned", "sat")])
def test_set_overflow_changes_only_values_that_do_not_fit(range_mode, native):
    other = {"wrap": "sat", "sat": "wrap"}[native]
    model, X = trained(4, range_mode)
    inside, outside = X * 0.01, X * 8
    before_in, before_out = model.predict(inside, verbose=0), model.predict(outside, verbose=0)
    set_overflow(model, other)
    np.testing.assert_array_equal(model.predict(inside, verbose=0), before_in)
    assert not np.array_equal(model.predict(outside, verbose=0), before_out)
    set_overflow(model, native)  # and back again: nothing else was changed
    np.testing.assert_array_equal(model.predict(outside, verbose=0), before_out)


def test_drifted_batches_keep_every_jet_with_its_label():
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from src.drift import MASS, MULTIPLICITY
    n = 1000
    X = pd.DataFrame({"id": np.arange(n), MASS: 80.0, MULTIPLICITY: 40.0}, dtype="float32")
    X.loc[::2, [MASS, MULTIPLICITY]] = [90.0, 50.0]
    before = X.copy()
    scaler = StandardScaler().fit(X.to_numpy())
    scaler.scale_[0] *= 1e-6     # hardly any noise on "id", so jets stay recognisable
    batches = DriftedBatches(X, np.arange(n), scaler, seed=0, batch_size=128)
    seen = []
    for i in range(len(batches)):
        inputs, labels = batches[i]
        ids = inputs[:, 0] * scaler.scale_[0] + scaler.mean_[0]
        np.testing.assert_allclose(ids, labels, atol=0.01)
        seen.extend(labels)
    assert sorted(seen) == list(range(n))
    pd.testing.assert_frame_equal(X, before)
