# Montage-flexible sEMG encoder: code and configuration

This repository holds the code and the exact run configurations behind the manuscript's results:
preprocessing, training and evaluation of the proposed encoder and of every baseline under
leave-one-subject-out (LOSO) cross-validation, and the EMG-EPN612 protocol. No data or model
weights are included; per-subject results are included only in `calibration_strategies/`.

## Requirements

- Python 3.11 (used for the batch runs). Package versions are not pinned anywhere in the code.
- `torch` (CUDA GPU expected for training; `rev_complexity.py` needs a PyTorch version that
  provides `torch.utils.flop_counter`), `numpy`, `scipy`, `scikit-learn`, `h5py`.
- TinyMyo baseline only: `safetensors`, plus `einops` and `timm` (imported by the TinyMyo model
  code of the BioFoundation repository, see below).

Everything runs from inside `code/` (`cd code`). The task lists contain one command per
line, relative to that folder.

## Directory layout and environment variables

| Variable | Default | Contents |
|---|---|---|
| `SEMG_ROOT` | the directory that contains `code/` | `data/` (raw archives and HDF5 shards), `experiments/` (one JSON per run), `third_party/` (TinyMyo) |

The self-supervised task lists write and read checkpoints at `../experiments/rv_ssl_ckpt/`,
i.e. they assume `SEMG_ROOT` is the parent of `code/` (the default). If you set `SEMG_ROOT`
elsewhere, change the `--out` / `--init` paths in `tasks/ssl.txt` and `tasks/ssl_down_trim.txt`.

Runs are idempotent: `rev_train.py` skips a run whose result file already exists (set
`REV_FORCE=1` to recompute) and uses a lock file so that two concurrent jobs do not run the same
task; the other runners also skip outputs that already exist.

## Data

- **NinaPro DB1, DB2, DB5**: download the per-subject preprocessed archives from the NinaPro
  website (https://ninapro.hevs.ch; registration required). `prep_ninapro.py` expects them as
  - `$SEMG_ROOT/data/ninapro/DB1/s{1..27}.zip`
  - `$SEMG_ROOT/data/ninapro/DB2/DB2_s{1..40}.zip`
  - `$SEMG_ROOT/data/ninapro/DB5/s{1..10}.zip`
- **EMG-EPN612**: download the dataset archive from its distributors (Zenodo record 4421500) and
  save it as `$SEMG_ROOT/data/epn_raw/EMG-EPN612.zip` (the code reads the
  `trainingJSON/userN/userN.json` and `testingJSON/userN/userN.json` members).

## Preprocessing

```bash
python prep_ninapro.py --db DB1        # also --db DB2, --db DB5
```
Per subject: 20-450 Hz band-pass (capped at 0.45 fs) and 50 Hz notch where the native rate allows,
resampling to 1 kHz, 300 ms windows at a 150 ms stride inside each `restimulus`/`rerepetition`
segment, 15% of rest windows kept (`--seed`, default 0). Output:
`$SEMG_ROOT/data/ninapro/<DB>/h5/s<n>.h5` with `data` (N, C, 300), `label`, `rep`, `coords`.

Signal variants for the sampling-rate experiments (derived from the shards above):
```bash
python rev_prep_signal.py --db DB2 --variant bw200
python rev_prep_signal.py --db DB2 --variant bw100
python rev_prep_signal.py --db DB1 --variant nat
python rev_prep_signal.py --db DB5 --variant nat
```

EMG-EPN612 (repetition-based protocol; output `$SEMG_ROOT/data/ninapro/EPN/h5/{train,test}_user<n>.h5`):
```bash
python rev_prep_epn.py --procs 8
```

## Proposed encoder

Model: `model.py` (`GestureClassifier` / `FusedEMGEncoder`); runner: `rev_train.py`; shared
training, calibration and scoring code: `rev_core.py`. Folds are 0-based (`--fold k` holds out
subject k+1). The headline configuration (all folds of DB1, DB2, DB5) is `tasks/ours.txt`:
each fold is run at both learning-rate candidates (1.5e-4 and 4e-4), each once as a final run
and once as a nested, subject-disjoint inner-validation run.

One LOSO fold (DB1, held-out subject 1), exactly as in `tasks/ours.txt`:
```bash
python rev_train.py --db DB1 --exp rv_ours_db1_lr1.5e-4 --fold 0 --seed 0 --lr 1.5e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --norm gain_mean --ref-scale 1 --robust --save-preds --cal-extra 1e-4:15
python rev_train.py --db DB1 --exp rv_ours_db1_lr1.5e-4_inner --fold 0 --seed 0 --lr 1.5e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --norm gain_mean --ref-scale 1 --inner-val 3
python rev_train.py --db DB1 --exp rv_ours_db1_lr4e-4 --fold 0 --seed 0 --lr 4e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --norm gain_mean --ref-scale 1 --robust --save-preds --cal-extra 1e-4:15
python rev_train.py --db DB1 --exp rv_ours_db1_lr4e-4_inner --fold 0 --seed 0 --lr 4e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --norm gain_mean --ref-scale 1 --inner-val 3
```
`--inner-val v` draws v validation subjects from the fold's training subjects (3 for DB1 and
DB2, 2 for DB5), trains on the rest and scores only the validation subjects; the held-out
subject is never used. The nested selection then keeps, for every (model, database, fold), the
final run whose learning rate has the highest inner score (mean of the 1- and 3-repetition
macro-F1 on the validation subjects). Each final run writes
`$SEMG_ROOT/experiments/<exp>/fold_<k>_s<seed>.json` (0-shot and k-shot scores on the standard,
two interleaved and the chronological repetition splits, window-level and pseudo-online metrics,
robustness suite) and, with `--save-preds`, the window predictions.

All folds, then seeds 1 and 2 (both learning rates; the nested selection of seed 0 is applied):
```bash
while read -r line; do python $line; done < tasks/ours.txt
while read -r line; do python $line; done < tasks/ours_seeds.txt
```
Any task list runs the same way; lines are independent and can be distributed over jobs.

## Subject-specific LDA

Hudgins features (MAV, RMS, WL, ZC, SSC) with LDA fitted on the held-out subject's first k
calibration repetitions only; the same run also fits the pooled (cross-subject) LDA and the
robustness suite. CPU only, all folds in one call (`tasks/lda.txt`):
```bash
python rev_lda.py --db DB1 --exp rv_lda_db1 --pooled --robust
python rev_lda.py --db DB2 --exp rv_lda_db2 --pooled --robust
python rev_lda.py --db DB5 --exp rv_lda_db5 --pooled --robust
```
The signal-variant LDAs are in `tasks/lda.txt` (`DB1_nat`, `DB5_nat`) and `tasks/lda_bw.txt`.

## Learned baselines

`--model` selects the baseline (`rev_baselines.py`, `rev_baselines_ext.py`); data, budget,
optimiser, schedule, calibration and scoring are those of the encoder. `tasks/baselines.txt`
holds every fold at two learning-rate candidates, final and inner-validation runs, e.g. for DB1
fold 0 (shown at the first candidate):

| Model | `--model` | LR candidates | Example (final run) |
|---|---|---|---|
| CNN, Cote-Allard et al. 2019 (AdaBN variant reported as `k0_adabn`) | `cnn` | 4e-4, 1e-3 | `python rev_train.py --db DB1 --model cnn --exp rv_cnn_db1_lr4e-4 --fold 0 --seed 0 --lr 4e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --robust --splits std,chrono` |
| TEMGNet, Rahimian et al. 2021 | `temgnet` | 4e-4, 1e-3 | `python rev_train.py --db DB1 --model temgnet --exp rv_temgnet_db1_lr4e-4 --fold 0 --seed 0 --lr 4e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --robust --splits std,chrono` |
| CNN + DANN, Ganin et al. 2016 (unlabelled calibration windows) | `dann` | 4e-4, 1e-3 | `python rev_train.py --db DB1 --model dann --exp rv_dann_db1_lr4e-4 --fold 0 --seed 0 --lr 4e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --robust --splits std,chrono` |
| SAFT-S, re-implemented from Olsson et al. 2026 | `saft` | 1e-4, 4e-4 | `python rev_train.py --db DB1 --model saft --exp rv_saft_db1_lr1e-4 --fold 0 --seed 0 --lr 1e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --robust --splits std,chrono` |
| SplashNet, re-implemented from Hadidi et al. 2025 | `splashnet` | 4e-4, 1e-3 | `python rev_train.py --db DB1 --model splashnet --exp rv_splashnet_db1_lr4e-4 --fold 0 --seed 0 --lr 4e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --robust --splits std,chrono` |
| TinyMyo, Fasulo et al. 2025 (fine-tuned) | `tinymyo` | 1e-4, 5e-4 | `python rev_train.py --db DB1 --model tinymyo --exp rv_tinymyo_db1_lr1e-4 --fold 0 --seed 0 --lr 1e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --epochs 10 --robust --splits std,chrono` |

The matching inner-validation run replaces `--exp ..._lr<x>` by `..._lr<x>_inner` and
`--robust --splits std,chrono` by `--inner-val 3` (DB1, DB2) or `--inner-val 2` (DB5). For
TinyMyo the later `--epochs 10` overrides `--epochs 50`. The same nested learning-rate selection
as for the encoder is applied. Extra seeds 1 and 2 for SAFT and TinyMyo
at each fold's selected learning rate are in `tasks/seeds.txt`.

The encoder trained on the calibration repetitions alone ("calibration only") is
`tasks/scratch.txt`, e.g.
`python rev_train.py --db DB1 --model scratch --exp rv_scratch_db1 --fold 0 --seed 0 --lr 4e-4 --splits std --kshots 1,3`.

**TinyMyo weights and code are third-party and must be downloaded separately.** The released
weights come from the TinyMyo authors' Hugging Face repository `PulpBio/TinyMyo`
(file `pretraining/TinyMyo.safetensors`, CC BY-ND 4.0); the model code comes from their
repository https://github.com/pulp-bio/BioFoundation (Apache-2.0). The code expects
- `$SEMG_ROOT/third_party/tinymyo/TinyMyo.safetensors`
- `$SEMG_ROOT/third_party/BioFoundation/` (a clone of the repository; `models/TinyMyo.py` is imported).

SAFT has no public code or weights and SplashNet's release is a two-wristband typing model, so
both are re-implemented from their papers in `rev_baselines_ext.py`.

## EMG-EPN612

One base model per seed is trained on the 306 training subjects; each of the 306 testing subjects is
evaluated like a NinaPro held-out subject: every recording is one repetition, calibration uses
the first k = 1, 2, 3 recordings of every class, and every k is scored on recordings 4-25
(majority vote per recording, macro-F1 over the six classes). The subject-specific LDA and the pooled LDA
are fitted in the same run. Testing subjects are split into 6 shards; `tasks/epn.txt` holds 3 seeds
x 6 shards, e.g.
```bash
python rev_epn.py --exp rv_epn --seed 0 --shard 0 --n-shards 6 --lr 4e-4 --epochs 50 --cal-epochs 30 --cal-lr 3e-4 --max-train 200000 --norm gain_mean --ref-scale 1
```

## Other experiments

| Task list | Runner | Content |
|---|---|---|
| `tasks/ablations.txt` | `rev_train.py --ablation` | component ablations, DB1, all folds: every combination of removing input normalization, coordinate encoding and cross-channel attention (7 variants; the complete model is the headline encoder), and training without channel masking; fixed learning rate 4e-4 |
| `tasks/budget.txt` | `rev_train.py` | training windows x epochs, DB2 and DB5 |
| `tasks/sweeps.txt` | `rev_train.py --base-subjects` | number of training subjects, DB2 and DB5 (three random subject subsets and seeds at 1.5e-4; one at 4e-4 on DB2) |
| `tasks/bandwidth.txt` | `rev_train.py --db DB2_bw200` etc. | bandwidth-matched and native-rate variants |
| `tasks/diag.txt`, `tasks/norm.txt` | `rev_train.py --norm / --ref-scale / --input-scale` | input-normalization comparison; `norm.txt` lists the runs not in `diag.txt` |
| `tasks/scale.txt` | `rev_train.py --ref-scale` | input-scale sweep (DB1, DB5) |
| `tasks/joint.txt` | `rev_joint.py` | one encoder trained on DB1+DB2+DB5, per-database controls, leave-one-montage-out |
| `tasks/ssl.txt` | `rev_ssl.py` | self-supervised pretraining (masked envelope, masked raw waveform, SimCLR, Barlow Twins), DB1 thirds held out |
| `tasks/ssl_down_trim.txt` | `rev_train.py --init` | downstream fine-tuning at the reduced (seeds 0, 1) and full (seed 0) budget |
| (none) | `rev_complexity.py` | size, FLOPs and latency: `python rev_complexity.py --out $SEMG_ROOT/experiments/rv_complexity/cpu.json` and `python rev_complexity.py --device cuda --out $SEMG_ROOT/experiments/rv_complexity/gpu.json` |

## File overview

| File | Purpose |
|---|---|
| `model.py` | proposed encoder, classifier and masked-reconstruction pretext |
| `rev_core.py` | data loading, repetition splits, training loop, calibration, scoring, robustness |
| `rev_models.py` | model factory, ablation flags, gain normalization with causal mean removal |
| `rev_baselines.py`, `rev_baselines_ext.py` | learned baselines |
| `rev_train.py`, `rev_lda.py`, `rev_epn.py`, `rev_joint.py`, `rev_ssl.py`, `rev_complexity.py` | experiment runners |
| `prep_ninapro.py`, `rev_prep_signal.py`, `rev_prep_epn.py` | preprocessing |
| `tasks/*.txt` | run configuration of every experiment (one command per line) |

## Calibration strategies

`calibration_strategies/` holds the code, splits, settings, per-subject results and cost measurements
of the comparison of four calibration strategies (NCM classifier, linear probe, scaled and full
fine-tuning) on this encoder. See `calibration_strategies/README.md`.
