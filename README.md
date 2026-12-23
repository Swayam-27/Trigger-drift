# Trigger drift

**Do tiny, low-bit neural networks break more easily when the detector drifts?**

I expected yes. For two of the three kinds of drift I tested, the answer was no: the *high*-bit networks lost more.

![Accuracy lost under drift](figures/drift_accuracy_lost.png)

## The setup, in one minute

At the LHC, bunches of protons cross about 40 million times a second. Nobody can store all of that, so a fast filter called the **trigger** decides in microseconds what to keep. Some of these decisions are now made by small neural networks running on FPGA chips.

FPGAs have little memory, so the networks store their numbers with only a few bits. A 16-bit network is close to exact. A 3-bit one can tell apart only 8 different values.

Studies of bit width usually test on clean data, the same kind the network was trained on. A real detector doesn't stay clean. Its calibration slowly shifts, extra collisions pile up and noise creeps in, while the network keeps running.

I couldn't find anyone who had measured how that drift interacts with bit width, so that's what this project does.

## What I did

- **Task:** guess what made a particle jet (gluon, quark, W, Z or top) from 16 numbers. This uses the standard hls4ml jet dataset, with 830,000 jets.
- **Network:** the standard hls4ml benchmark, 16 → 64 → 32 → 32 → 5.
- **Bit widths:** 16, 12, 8, 6, 4, 3 and 2, quantized with HGQ2. Each width was trained with 5 seeds and two ways of choosing number ranges, for 70 networks plus a float baseline.
- **Drift:** three kinds, each applied before scaling, the way a real detector would cause it:

| Drift | What it imitates | What I change |
|---|---|---|
| Energy scale | calibration a bit off | jet mass × (1 ± up to 10%) |
| Pileup | extra overlapping collisions | particle count + 2, 5 or 10 |
| Resolution | a noisier detector | small random noise on all 16 features |

- **Hardware check:** the networks were converted to C++ with hls4ml and run again. Over 166,000 test jets, the C++ picked the same class as Keras for at least 99.998% of them, drifted jets included.

## What I found

### 1. Choosing the range matters more than I expected

When each range is set to cover the largest value seen in training, a few extreme jets stretch it. At 3 bits, most normal values then round to the same step. If the network learns its ranges instead and clamps the extremes, low-bit accuracy improves a lot:

| Bits | Range covers the max | Learned range |
|---|---|---|
| 16 | 76.6% | 76.6% |
| 6 | 72.4% | 75.9% |
| 4 | 59.0% | 74.1% |
| 3 | 50.0% | 72.3% |
| 2 | 20.1% (just guessing) | 68.4% |

The float network gets 76.5%. The rest of this README uses the learned-range networks.

### 2. More bits, more to lose

This is accuracy lost in percentage points, averaged over all drift strengths and 5 seeds:

| Bits | Energy scale | Pileup | Resolution |
|---|---|---|---|
| 16 | 7.1 | 1.0 | 4.4 |
| 8 | 6.9 | 1.0 | 4.1 |
| 4 | 4.7 | 1.0 | 2.6 |
| 3 | 1.7 | 1.1 | 2.1 |

It isn't only that the low-bit network has less to lose. When the mass reads 10% low, the 3-bit network **ends up ahead**: 69.1% against 54.0% for 16 bits.

**A likely reason:** W and Z jets have similar masses, around 80 and 91. A 16-bit network can learn a very fine dividing line between them. Shift the mass by 10% and a Z looks like a W. In a quick check on one seed, almost all of that loss came from W and Z jets. A 3-bit network can't store such a fine line; its mass steps are about 28 apart. It does worse on clean data, but a small shift often doesn't move a jet to a new step, so its answer stays the same.

Pileup is the exception. It costs every bit width about 1 point.

### 3. You can train some of it away

I retrained the 16-, 4-, 3- and 2-bit networks with a small random drift on every training batch:

![Before and after drift-aware training](figures/before_after.png)

With the mass 10% low, the 16-bit network now keeps **70.1%** instead of 54.0%. The price is about **1 point on clean jets**, from 76.6% to 75.5%. So it depends on how much drift you expect. For a 2% shift, normal training still wins. By 5%, drift-aware training does.

## Limits

- These drifts are simplified models, not real detector conditions. Real pileup, for example, changes more than just the particle count.
- The study uses one dataset and one small network.
- The drift-aware networks were tested on the same kinds of drift they trained on. Drift kinds they never saw are untested.
- The W/Z explanation comes from a check on one seed, not a full study.

## Run it yourself

```bash
pip install -r requirements.txt
pytest tests/
```

Then run the notebooks in `notebooks/` in order, from `00` to `05`. The hls4ml steps need Linux with g++, so I ran the heavy parts on Kaggle with `kaggle_runner.ipynb`.

Every number above comes from `results/results.csv`, which has one row per evaluation. The plots are drawn only from that file.

## Test your own model

Have a jet tagger trained on the same 16 features? One call runs every drift on it:

```python
from src.drift import drift_test

table = drift_test(model, X_test_raw, y_test, scaler)
print(table)
```

- `model`: a Keras model, a compiled hls4ml model, or any function that returns class scores
- `X_test_raw`: raw (unscaled) test features as a DataFrame
- `scaler`: the scaler your model was trained with

You get one row per test set (clean first) with accuracy, macro AUC, and accuracy lost in points. Here is what part of it looks like for one of my 3-bit networks:

```
  drift_kind  strength  accuracy  accuracy_lost
        none      0.00    0.7203          0.00
energy_scale     -0.10    0.6593          6.10
      pileup     10.00    0.6961          2.42
  resolution      0.10    0.6720          4.83
```

## Code map

| File | Job |
|---|---|
| `src/data.py` | load the jets, 80/20 split, fit the scaler on training jets only |
| `src/models.py` | float and quantized networks, normal and drift-aware training |
| `src/drift.py` | the three drifts |
| `src/hls.py` | turn a network into C++ and run it |
| `src/evaluate.py` | accuracy and AUC |
| `src/figures.py` | every plot |

## Built with

[HGQ2](https://github.com/calad0i/HGQ2) for quantization-aware training, [hls4ml](https://fastmachinelearning.org/hls4ml/) for the C++ conversion, and the `hls4ml_lhc_jets_hlf` dataset from OpenML.

## License

MIT. See `LICENSE`.
