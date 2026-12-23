"""Check that drift() changes what it should, and nothing else."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import scale  # noqa: E402
from src.evaluate import softmax  # noqa: E402
from src.drift import MASS, MULTIPLICITY, STRENGTHS, drift, drift_test, random_drift  # noqa: E402

# Made-up jets: four features of very different size
STD = np.array([0.01, 1.0, 40.0, 20.0])


@pytest.fixture
def X():
    values = np.random.default_rng(0).normal(size=(20000, 4)) * STD + 5 * STD
    return pd.DataFrame(values.astype("float32"),
                        columns=["small", "medium", MASS, MULTIPLICITY])


def rng():
    return np.random.default_rng(1)


@pytest.mark.parametrize("kind", STRENGTHS)
def test_strength_zero_changes_nothing(X, kind):
    pd.testing.assert_frame_equal(drift(X, kind, 0, rng(), train_std=STD), X, check_exact=True)


@pytest.mark.parametrize("kind", STRENGTHS)
def test_original_is_not_modified(X, kind):
    before = X.copy()
    drift(X, kind, STRENGTHS[kind][-1], rng(), train_std=STD)
    pd.testing.assert_frame_equal(X, before, check_exact=True)


@pytest.mark.parametrize("strength", STRENGTHS["energy_scale"])
def test_energy_scale_multiplies_only_the_mass(X, strength):
    out = drift(X, "energy_scale", strength)
    np.testing.assert_allclose(out[MASS], X[MASS] * (1 + strength), rtol=1e-6)
    pd.testing.assert_frame_equal(out.drop(columns=MASS), X.drop(columns=MASS), check_exact=True)


@pytest.mark.parametrize("strength", STRENGTHS["pileup"])
def test_pileup_adds_only_to_the_particle_count(X, strength):
    out = drift(X, "pileup", strength)
    np.testing.assert_allclose(out[MULTIPLICITY], X[MULTIPLICITY] + strength, rtol=1e-6)
    pd.testing.assert_frame_equal(out.drop(columns=MULTIPLICITY),
                                  X.drop(columns=MULTIPLICITY), check_exact=True)


@pytest.mark.parametrize("strength", STRENGTHS["resolution"])
def test_resolution_noise_has_the_right_size_for_every_feature(X, strength):
    noise = (drift(X, "resolution", strength, rng(), train_std=STD) - X).to_numpy("float64")
    np.testing.assert_allclose(noise.std(axis=0), strength * STD, rtol=0.03)
    assert np.all(np.abs(noise.mean(axis=0)) < 0.05 * strength * STD)


def test_same_seed_gives_same_noise(X):
    a = drift(X, "resolution", 0.1, np.random.default_rng(7), train_std=STD)
    b = drift(X, "resolution", 0.1, np.random.default_rng(7), train_std=STD)
    c = drift(X, "resolution", 0.1, np.random.default_rng(8), train_std=STD)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert not a.equals(c)


def test_the_shift_survives_scaling(X):
    """The old scaler must not hide the drift: +5 particles is +5/std after scaling."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X.to_numpy())
    shift = scale(drift(X, "pileup", 5), scaler) - scale(X, scaler)
    np.testing.assert_allclose(shift[:, 3], 5 / scaler.scale_[3], rtol=1e-3)


def test_bad_input_is_refused(X):
    with pytest.raises(ValueError):
        drift(X, "typo", 0.1)
    with pytest.raises(ValueError):
        drift(X, "resolution", 0.1)


def test_random_drift_stays_inside_the_tested_range(X):
    small, r, seen = X.iloc[:200], rng(), set()
    for _ in range(200):
        out = random_drift(small, r, STD)
        if not np.array_equal(out["small"], small["small"]):
            seen.add("resolution")
            assert (out["small"] - small["small"]).std() < 0.13 * STD[0]
            continue
        ratio, extra = (out[MASS] / small[MASS]).mean(), (out[MULTIPLICITY] - small[MULTIPLICITY]).mean()
        assert 0.899 < ratio < 1.101 and -0.01 < extra < 10.01
        seen |= {"energy_scale"} if abs(ratio - 1) > 1e-6 else set()
        seen |= {"pileup"} if extra > 0.5 else set()
    assert seen == set(STRENGTHS)


def fake_tagger(kind):
    """A made-up tagger that only looks at the (scaled) mass: class 1 if heavy."""
    def scores(X):
        heavy = (X[:, 2] > 0).astype("float64")
        logits = np.stack([-heavy, heavy], axis=1) * 3
        return softmax(logits) if kind == "probs" else logits
    return scores


@pytest.mark.parametrize("kind", ["probs", "logits"])
def test_drift_test_gives_one_row_per_test_set(X, kind):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X.to_numpy())
    y = (X[MASS] > X[MASS].mean()).astype(int).to_numpy()
    table = drift_test(fake_tagger(kind), X, y, scaler)
    assert len(table) == 1 + sum(len(s) for s in STRENGTHS.values())
    assert table.iloc[0]["drift_kind"] == "none" and table.iloc[0]["accuracy"] == 1.0
    assert table.iloc[0]["accuracy_lost"] == 0
    pileup = table[table["drift_kind"] == "pileup"]
    assert (pileup["accuracy_lost"] == 0).all()            # it ignores the particle count
    big = table[(table["drift_kind"] == "energy_scale") & (table["strength"] == 0.10)]
    assert big["accuracy_lost"].item() > 0                  # but heavier mass fools it


def test_drift_test_and_logits_give_the_same_accuracy(X):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X.to_numpy())
    y = (X[MASS] > X[MASS].mean()).astype(int).to_numpy()
    a = drift_test(fake_tagger("probs"), X, y, scaler)
    b = drift_test(fake_tagger("logits"), X, y, scaler)
    np.testing.assert_array_equal(a["accuracy"], b["accuracy"])
