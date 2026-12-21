# CLAUDE.md: trigger-drift

Read this whole file before doing anything in this repo.

## What this project is

A small research project by a 3rd-year CS student. The question:

> When a small jet-tagging neural network for the LHC trigger is quantized to fewer bits (16 down to 2), does the low-bit version lose more accuracy than the high-bit version when the input data drifts a little?

Trigger networks run on FPGAs in fixed point, with very few bits. They're trained on one set of conditions and then run while the detector drifts (energy calibration shifts, more pileup, more noise). Bit-width sweeps in the literature only report accuracy on clean, in-distribution test data. Nobody seems to have measured robustness to drift as a function of bit width. That's the gap.

Hard deadline: CERN openlab application, 21 January 2027, 23:59 Geneva time. The first result must exist well before that.

## The person you're working with

- New to quantization, hls4ml, HGQ2 and particle physics. Knows Python, NumPy, pandas, scikit-learn, and basic Keras (has trained a CNN before). Is learning PyTorch.
- Has about 10 hours a week.
- Will have to explain every result in an interview or an email to CERN researchers. So:
  - Explain what each piece of code does in plain words, briefly, when you write it.
  - When a result looks surprising, stop and help work out why before moving on.
  - Never invent, guess or "fill in" results. Every number in the report must come from `results/results.csv`.
- Prefers plain, direct writing. No hype in README or report text.

## Decisions already made (don't change without asking)

| Decision | Choice |
| --- | --- |
| Dataset | `hls4ml_lhc_jets_hlf` from OpenML (830,000 jets, 16 high-level features, 5 classes: g, q, t, w, z). Particle-level version is out of scope (future work only) |
| Model | Standard hls4ml benchmark MLP: 16 inputs, Dense 64, 32, 32 with ReLU, Dense 5 with softmax |
| Quantization | HGQ2 (Keras 3). Inputs, weights and activations quantized at the SAME bit width per model |
| Bit widths | 16, 12, 8, 6, 4, 3, 2 |
| Seeds | 5 per bit width, for each of the two range methods (2 x 35 quantized models) plus a float baseline |
| Integer bits | Two methods, both kept (decided 2026-12-20). `quant`: from the largest value in the training data, no extra headroom, wrap. `quant_learned`: range trained with the weights, outliers saturate. Reason: with the max method, outliers stretch the range and low-bit models lose far more clean accuracy than they should. Extra question: do the tighter learned ranges break more easily under drift? |
| Input ranges | One range per input feature, same bit width for all |
| Final scores | The 5 output scores are not quantized; softmax is applied outside the model |
| 2-bit models | Shown in the clean plot. Leave any model that is at chance level out of drift conclusions: it has no accuracy to lose |
| Overflow | Test both wrap (hls4ml default) and saturate in the hls4ml check |
| Main metric | Accuracy for the headline plot. Macro AUC (one-vs-rest) as the second plot |
| Fixes to test | Drift-aware training on the learned-range models at 16, 4, 3 and 2 bits, 5 seeds each (decided 2026-12-21). Reason: Phase 4 showed the high-bit models lose the most, so 16 bits is included. Saturate was tested in Phase 4 and is not a separate fix: it changes nothing for `quant`, and `quant_learned` already uses it |

## Drift kinds

One function: `drift(X_raw, kind, strength, rng)` returns a drifted copy of the RAW (unscaled) feature array.

| kind | real-life meaning | what it does | strengths |
| --- | --- | --- | --- |
| `energy_scale` | detector reads energies a bit high/low | multiply the jet mass column by (1 + s) | -0.10, -0.05, -0.02, +0.02, +0.05, +0.10 |
| `pileup` | extra overlapping collisions | add k to the multiplicity column | 2, 5, 10 |
| `resolution` | detector gets noisier | add Gaussian noise to every feature, sigma = strength x that feature's std on the training set | 0.02, 0.05, 0.10 |

Rules:
- Only the mass column moves for `energy_scale`. Most other features are ratios of energies, so a uniform energy shift cancels out of them.
- Confirm the real column names when the data is loaded (the last two are the jet mass and the particle count; print `X.columns` and use the exact names). Don't hard-code a guess.
- Drift is applied to raw features, THEN the saved training scaler is applied. Never refit the scaler on drifted or test data.
- Strength 0 must reproduce clean accuracy exactly. Add a test for that.
- Drift randomness uses its own seeded `rng`, so results are reproducible.

## Repo layout

```
trigger-drift/
  CLAUDE.md
  README.md
  requirements.txt
  src/
    data.py        load from OpenML, 80/20 split (fixed seed), fit + save StandardScaler on train only
    models.py      float MLP builder, HGQ2 MLP builder (bits as an argument)
    drift.py       drift(X_raw, kind, strength, rng)
    hls.py         convert a model with hls4ml, set overflow mode, compile, predict
    evaluate.py    accuracy + macro AUC for a model on (possibly drifted) data
    results.py     append one row to results/results.csv
  notebooks/
    00_setup.ipynb  01_baseline.ipynb  02_bitwidths.ipynb  03_drift.ipynb
    04_experiment.ipynb  05_fix.ipynb  06_figures.ipynb
  tests/
    test_drift.py
  results/results.csv
  models/          saved models (gitignored if large)
  figures/
  report/
```

Keep logic in `src/` and keep notebooks thin: they call `src/` functions and show output.

## Results CSV (single source of truth)

Every evaluation appends exactly one row with these columns:

`run_id, timestamp, phase, model_kind, bits, seed, backend, overflow, drift_kind, drift_strength, accuracy, auc_macro, n_test`

- `model_kind`: `float`, `quant`, `quant_learned`, `quant_driftaware`
- `bits`: integer, or empty for float
- `backend`: `keras` or `hls4ml`
- `overflow`: `wrap`, `sat`, or empty for Keras
- `drift_kind`: `none`, `energy_scale`, `pileup`, `resolution`

All plots are made from this CSV. Never write results anywhere else.

## Where code runs

- The user writes code with you locally (Windows). Pure Python parts (data, models, drift, training of these tiny models) can run locally on CPU.
- hls4ml `compile()` needs a Linux C++ toolchain (g++), so the hls4ml steps and the full experiment loop run on a Kaggle notebook (Internet enabled). Write code that works on both.
- Do NOT use Vivado/Vitis synthesis (`build()`). Only `compile()` + `predict()` for bit-exact C++ emulation. Use the Vitis backend setting in the config, as current hls4ml docs do.
- No GPU needed.

## Tools and versions

- Keras 3.x (check `keras.__version__`). Original QKeras does NOT work with Keras 3; don't use it. If HGQ2 install fails and can't be fixed in a day, fall back to QKerasV3, and tell the user.
- HGQ2: `pip install HGQ2`. Before writing HGQ2 code, read the official docs and the example notebook `example/small_jet_tagger.ipynb` in the HGQ2 repo (https://github.com/calad0i/HGQ2, docs https://calad0i.github.io/HGQ2/). Don't guess the API from memory; check it.
- hls4ml: `pip install hls4ml` (1.3.x at time of writing). Docs: https://fastmachinelearning.org/hls4ml/. The tutorial Part 4 shows the pattern of comparing Keras predictions with `hls_model.predict()` after `compile()`.
- Fix random seeds everywhere (NumPy, Keras, Python).

## Phases (do them in order, one at a time)

0. Setup: env, installs, run the official hls4ml tutorial Part 1 once on Kaggle. Done when a model has become C++ and `compile()` + `predict()` worked.
1. Baseline: `data.py`, float MLP, test accuracy. Done when accuracy is roughly 70 to 76% (what tutorials report). Write the first CSV row.
2. Bit widths: HGQ2 MLP at each bit width x 5 seeds, clean accuracy. Done when the accuracy vs bits plot is flat down to about 6 bits and then falls.
3. Drift: `drift.py` + tests + histograms of each feature before/after. Done when strength 0 matches clean exactly and shifts look as expected.
4. Main experiment: every model x every drift kind x every strength (Keras). Then hls4ml check on the 16-, 6- and 3-bit models, with wrap and with saturate, clean and drifted. Done when the headline plot exists (bits on x, mean accuracy lost on y, error bars over seeds, one line per drift kind) plus the AUC version, plus a table of Keras vs hls4ml agreement.
5. Fixes: drift-aware training (each batch gets a random small drift of a random kind) for the learned-range models at 16/4/3/2 bits. Rerun Phase 4 on them (hls4ml check at 16 and 3 bits, saturate). Done when a before/after plot exists.
6. Write-up: clean repo, README with the headline plot first, a function others can call to run the drift test on their own hls4ml model, 4-page report.

Checkpoints: end of week 1 = Phases 0 to 1 done and at least 3 bit widths working. If HGQ2 blocks progress for more than 2 days, switch to the fallback and say so.

## How to work in this repo

- Do one phase (or one sub-step) at a time. Don't build ahead.
- Run small first: a few thousand rows and 1 to 2 epochs to check the code works, then the full run.
- After each step, say in 2 to 4 plain sentences what changed and what to look at.
- Commit after each working step with a clear message.
- If something fails, show the error and the likely cause before changing lots of code.
- Ask before changing any decision in the table above.

## Useful references

- hls4ml tutorial: https://fastmachinelearning.org/hls4ml-tutorial/
- HGQ2 docs: https://calad0i.github.io/HGQ2/
- HGQ paper: https://arxiv.org/abs/2405.00645
- AutoQKeras paper: https://arxiv.org/abs/2006.10159
- Original hls4ml paper (this dataset): https://arxiv.org/abs/1804.06913
- CMS note on AXOL1TL pileup dependence (motivation): https://twiki.cern.ch/twiki/bin/view/CMSPublic/AXOL1TL2025
