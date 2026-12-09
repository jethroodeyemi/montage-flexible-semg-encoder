# Calibration strategies for the shared sEMG encoder

Code, splits, settings and per-subject results of the study "Personalization of a Cross-Subject Surface
Electromyography Encoder Under a Small Calibration Budget" (Odeyemi and Zhang). Four strategies use the
same k calibration repetitions of a test subject on one shared encoder: the nearest class mean (NCM)
classifier, a linear probe, scaled fine-tuning and full fine-tuning. A subject-specific LDA classifier is
the classical reference. Evaluation is leave-one-subject-out on NinaPro DB1, DB2 and DB5.

## Layout

| Path | Content |
|---|---|
| `tool/model.py` | The shared encoder (rolling normalization, per-channel temporal convolution, electrode-coordinate position encoding, transformer over channel tokens, attention pooling, linear head) |
| `harness/prep_ninapro.py` | Conditioning and windowing of the NinaPro recordings (band-pass, notch, resampling to 1 kHz, 300-sample windows, 150-sample stride, 15% of rest windows kept) |
| `harness/train_ch5.py` | One encoder per test subject, then the unadapted encoder and the four strategies at every budget; trial-level macro-F1 by majority vote and window accuracy |
| `harness/baseline_classical.py` | Subject-specific LDA classifier on five features per channel (MAV, RMS, WL, ZC, SSC) |
| `analysis/analysis_saved.py` | Means, shares of the gain of full fine-tuning, paired Wilcoxon tests, bootstrap confidence intervals and rank-biserial correlations from the saved per-fold results |
| `analysis/lda_data.py`, `analysis/lda_all.py` | Re-creation of the LDA features from the public NinaPro zips and the LDA classifier at every budget, with window accuracy and the per-window, per-channel standard deviation of the conditioned signal |
| `analysis/cost.py` | Wall-clock time, floating-point operations, peak memory and stored values of each strategy on a CPU |
| `config/splits.json` | Calibration repetitions (in the order used), test repetitions and budgets of each database |
| `config/hyperparameters.json` | Training and calibration settings (the same for all four strategies) |
| `experiments/` | Saved per-fold results of the study (`exp_0044_ch5_db1`, `exp_0046_ch5_db2`, `exp_0045_ch5_db5`) and of the LDA classifier at k = 1 and 3 (`exp_0000_classical_db*_all`) |
| `results/` | Per-subject results of every strategy and of the LDA classifier at every budget, and the cost measurements |

## Running

Requirements: Python 3.10 or later, PyTorch, NumPy, SciPy, scikit-learn and h5py. The NinaPro databases are
distributed by the NinaPro consortium (https://ninapro.hevs.ch/) and need registration.

Place the downloaded zips in `data/ninapro/DB1/`, `data/ninapro/DB2/` and `data/ninapro/DB5/` (or set
`NINAPRO_ROOT` and `SEMG_ROOT`), then run from this folder:

    python harness/prep_ninapro.py --db DB1   # conditioning and windowing, writes data/ninapro/DB1/h5
    python harness/train_ch5.py --db DB1 --exp exp_0044_ch5_db1 --epochs 50 --cal-epochs 30 \
        --lr 4e-4 --cal-lr 3e-4 --max-train 200000 --kshots 1,2,3,5
    python harness/baseline_classical.py --db DB1 --exp exp_0000_classical_db1_all --folds all
    python analysis/analysis_saved.py         # statistics from experiments/, written to results/

DB2 and DB5 use the same settings with `--kshots 1,2,3,4`. The saved DB2 and DB5 runs were made with
`--kshots 1,2,3,5` before `train_ch5.py` checked the budget against the four calibration repetitions; a
budget of 5 then uses all four, so those results are reported as k = 4.

The study trained one encoder per test subject on a GPU. `analysis/cost.py` times the adaptation of each
strategy on a CPU; `python analysis/cost.py one DB1 1 ft` prints one measurement as a JSON line.
The timing runs use synthetic windows; the field `stored_values` in `results/cost_raw.jsonl` counts the
classes of those runs, and Table 10 of the paper gives the stored values for the classes of each database.
