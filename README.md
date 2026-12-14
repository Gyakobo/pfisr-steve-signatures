# pfisr-steve-signatures

Which radar signatures mark STEVE/SAID conditions over Poker Flat? A reproducible re-examination of PFISR ion-temperature enhancements (2014–2016): the original 2022–2023 detection method rerun on freshly downloaded data, a corrected detector, a pre-registered test, an Isolation Forest comparison and a self-supervised neural network.

**Status:** analysis complete up to the point where independent labels are needed. No event here is a *confirmed* STEVE: confirming one needs optical observations (all-sky cameras or citizen-science reports), which this project does not yet have. Every detection below is a candidate.

## Findings at a glance

- **The original method does not isolate rare events.** On 836 freshly downloaded files it finds peaks in 822–830 of them (4,461 at 240 km, 4,496 at 275 km), and fit failures (Ti up to 10¹³ K) distort it.
- **A corrected detector finds rare, physically distinct events:** 73 (240 km) and 71 (275 km) in 2014–2015, 55–68% with Te < Ti, the signature of frictional ion heating, against 6% of ordinary samples.
- **The post-midnight clustering reported at CEDAR 2023 comes from the method, not the data.** With the corrected detector, the MLT dependence cannot be resolved either way: the post- to pre-midnight ratio is 1.64 (95% interval 0.89–3.00) at 240 km, comparing like observing modes. The pre-registered 2016 test was inconclusive (2 vs 1 events).
- **The archive itself shapes event rates:** 5-min "fitcal" files give about 25 times fewer events than 5-min "cal" files.
- **A self-supervised neural network (80,112 parameters) learns ordinary ionospheric behaviour without labels.** Its most unusual windows contain the 2015 storms, track Kp (ROC AUC 0.76–0.84 for Kp ≥ 5, including on 2016, never used in training) and fall mostly on the nightside. It marks disturbed periods; telling STEVE apart from other disturbances needs labelled nights.

## 1. Three methods on the same data

![Candidate events by magnetic local time: original method, corrected detector, neural network](docs/figures/mlt_three_methods.png)

*Candidate Ti enhancements by AACGM magnetic local time, 2014–2015, PFISR field-aligned beam, gates nearest 240 and 275 km. (a) The original method (per-file 3.5-sigma peak finder with only a Ti < dTi screen), rerun unchanged on freshly downloaded files: peaks per observed hour. In 2023 these detections were reported as STEVE-related. (b) The corrected detector (version 2): fit screening, 2 h rolling baseline, a score that combines dTi with the local natural scatter, events at z ≥ 3.5; events per observed hour. (c) The self-supervised neural network: share of 2 h windows in the top 1% of its adjusted anomaly score. Error bars: exact Poisson (a, b) and Clopper-Pearson (c) 95% intervals. Shading: 0–6 MLT. 385–386 files; 7,762 and 7,933 observed hours.*

**How to read it.** Panel (a) reproduces the shape the original analysis saw: about 0.5–0.7 "events" per observed hour at night, more after midnight, almost none at noon. But at that rate nearly every night has several, which is what a threshold set per file produces in noisier nightside data, not what a rare phenomenon looks like. With fits screened and the score tied to measurement error and local scatter (b), the rate falls about 30-fold, the post-midnight excess is no longer distinguishable, and a modest peak appears near 19 MLT. The network (c), which knows nothing of thresholds, puts its most unusual windows on the nightside: 1.7–2.7% of windows at 0–5 MLT and up to 2.5% near 23 MLT, against 0.4% or less around noon. That nightside preference is consistent with auroral and subauroral activity, but the network was not trained to recognise STEVE, and campaign observing (run on active nights) may contribute.

### The same results in the poster's layout

These redraw the 2023 CEDAR poster's Figure 7 (each candidate by MLT, then counts per 3 h of MLT) for each method, over all three years, 2014–2016. As on the poster, a 275 km candidate counts only when the 240 km gate has one in the same file within 30 min. Unlike the poster, there is no Swarm filter: those selections came from the original repository, which this analysis does not use. Counts are raw, not divided by observing time; the rates are in the figure above.

![Original method in the poster's layout](docs/figures/poster_mlt_original.png)

*The original method, rerun on fresh data: 2,511 peaks at 275 km confirmed at 240 km. The log scale is needed because 30 peaks exceed 20,000 K and one reaches 10¹³ K, values no ionosphere produces. The poster's Figure 7 showed 189 after the Swarm filter.*

![Corrected detector in the poster's layout](docs/figures/poster_mlt_corrected.png)

*The corrected detector (version 2): 40 events at 275 km confirmed at 240 km (38 in 2014–2015, 2 in 2016). Still nightside-weighted, with no events at 15–18 MLT.*

![Neural network in the poster's layout](docs/figures/poster_mlt_network.png)

*The neural network: the 201 windows in the top 1% of the adjusted anomaly score (threshold set on 2014–2015), merged into 92 episodes where windows overlap, each drawn at its highest-scoring window. The score uses both altitudes at once, so no separate 240 km check applies. 69 of 92 episodes fall at 18–6 MLT, 7 at 12–18. These are unusual periods, not identified STEVE events.*

## 2. The neural network

A **masked autoencoder**: a 1D convolutional network that sees a 2-hour window of PFISR data with 30% of its 5-minute bins hidden, and learns to fill them in. Trained this way on unlabelled data, it learns what ordinary behaviour looks like. Windows it reconstructs badly are unusual (the *anomaly score*), and its internal summary of each window (a 32-number *embedding*) is the input for a future STEVE classifier.

```mermaid
flowchart LR
    A["2 h window<br/>24 bins x 16 channels<br/>(10 measured + 6 mode/product)<br/>+ observed mask"] --> B["Input conv 1x1<br/>32 to 64 channels"]
    B --> C["4 residual conv blocks<br/>kernel 3, dilation 1, 2, 4, 8<br/>GroupNorm + GELU"]
    C --> D["Decoder: 2 residual conv blocks<br/>+ conv 1x1, 64 to 16"]
    D --> E["Reconstructed window<br/>loss on hidden bins only"]
    C --> F["Mean over time<br/>+ linear 64 to 32"]
    F --> G["Embedding<br/>(for a STEVE classifier)"]
```

**Inputs (10 measured channels, at each of the two gates):** Ti residual from its 2 h rolling median, the detector's score, Te residual, log₁₀ Ne residual, Te/Ti. Six further, always-visible channels give the integration time (1, 3, 5 min) and product (cal, fitcal, plain), so the network does not mistake archive differences for anomalies.

**Weights.** 80,112 trainable parameters in 30 tensors, of which **9 are weight matrices**: 8 convolution kernels and 1 linear layer. Every tensor is listed in [`results/model_parameters.csv`](results/model_parameters.csv).

| Part | Weight matrices (shape) | Parameters |
| --- | --- | --- |
| Input projection | 1 conv kernel (64 x 32 x 1) | 2,112 |
| Encoder, 4 residual blocks | 4 conv kernels (64 x 64 x 3 each) | 49,920 |
| Embedding head | 1 linear matrix (32 x 64) | 2,080 |
| Decoder, 2 blocks + output | 2 conv kernels (64 x 64 x 3) + 1 (16 x 64 x 1) | 26,000 |
| **Total** | **9 weight matrices**, plus 9 bias vectors and 6 GroupNorm scale/shift pairs | **80,112** |

**The weights as pictures.** Each heatmap is one weight matrix: red positive, blue negative, white near zero. Each convolution kernel is drawn as three 64 × 64 tiles, one per time step it reads (earlier, same, later, spaced by its dilation).

![All nine weight matrices of the trained network](docs/figures/nn_weight_matrices.png)

*The nine weight matrices of the trained model (models/ssl_mae.pt), with parameter counts in brackets. Colour scale ±0.25 for the top row and ±0.12 for the convolution blocks (1.3% of their weights lie beyond it).*

Trained weights of a network this size look like noise to the eye; the structure is in how they differ from where they started. The training seed lets the starting weights be rebuilt exactly, so the summary below measures what training changed.

![What training changed in each layer](docs/figures/nn_weight_summary.png)

*(a) Relative change from the starting weights, per layer. (b) Size of the input layer's weights for each input channel (the value weights; the seen-mask weights are not shown). (c) Mean absolute weight for each time step of each convolution block.*

- **The encoder and decoder blocks did the learning** (weights moved 62–79% from their start); the input and output layers moved about a third.
- **The input layer leans on electron density and Te/Ti** at both gates more than on Ti itself (b).
- **Each block weighs the same time step most**, with its neighbours close behind (c): it reads short-range context rather than ignoring it.
- **Two parts never trained**, by design of the loss rather than by error in training. The settings rows of the output layer are never scored, since those channels are never hidden. More important, the **embedding layer is bit-identical to its random start**: the reconstruction loss does not pass through it, so it never received a gradient. The 32-number embedding is therefore a fixed random projection of the encoder's (trained) time-averaged features. This does not affect the anomaly score or any result above, but before the STEVE classifier is trained the embedding should be the encoder's 64 averaged features themselves.

**Training.** AdamW (learning rate 0.001, cosine schedule), batch 256, 40 epochs, on an NVIDIA RTX 3070 Ti. 2014–2015 windows are split by night: 80% train (12,124 windows), 20% of nights held out (3,207). 2016 (10,349 windows) is scored only, never used for fitting or model choice. Kept: the epoch with the lowest held-out loss.

![Training curve and anomaly score versus Kp](docs/figures/model_training_kp.png)

*(a) Reconstruction loss per epoch (normalised units) on training and held-out nights; the dot marks the epoch kept. (b) Share of windows in the top 1% of the adjusted anomaly score, by GFZ Kp at the window centre, 2014–2016; Clopper-Pearson 95% intervals. Kp was never shown to the network.*

**What it finds** (top windows by adjusted score, one per file):

| UTC start | MLT | Mode | Year split | Detector event in window |
| --- | --- | --- | --- | --- |
| 2014-02-23 17:05 | 6.8 | 3 min | train | yes |
| 2015-03-17 11:00 | 0.9 | 1 min | held out | yes (St. Patrick's Day storm) |
| 2016-01-20 18:45 | 8.4 | 5 min | 2016 | no |
| 2015-10-17 05:30 | 19.8 | 5 min | held out | yes |
| 2015-10-12 06:10 | 20.4 | 3 min | held out | yes |
| 2014-03-28 15:00 | 4.7 | 5 min | train | yes |
| 2014-03-06 15:05 | 4.8 | 3 min | train | no |
| 2016-05-03 05:00 | 19.0 | 5 min | 2016 | no |

Windows on 2015-06-22/23 and 2015-12-20, other major storms, rank in the top 0.6%. Full list: [`results/ssl_scores.csv`](results/ssl_scores.csv).

**Next step:** `experiments/15_train_classifier.py` trains a STEVE classifier on the embeddings as soon as an independent list of optically confirmed STEVE/SAID nights over PFISR exists (at least 10 positive nights, folds grouped by night).

## 3. Other results

- **Threshold sensitivity:** across 15 configurations of the corrected detector, the post- / pre-midnight ratio stays between 0.63 and 3.4, with 35 of 36 intervals including 1 ([`results/stage4_sensitivity.csv`](results/stage4_sensitivity.csv)).
- **Detection efficiency:** planted 15-min enhancements are found half the time at about 400–1,600 K, depending on integration time ([`results/stage4b_injection.csv`](results/stage4b_injection.csv)).
- **Isolation Forest:** at the same alarm budget it does not beat the corrected detector on short enhancements; with absolute-scale features it flags sustained strong heating (median 4,000+ K, 55–60% Te < Ti) that the detector mutes ([`results/if_recovery.csv`](results/if_recovery.csv)).
- **Pre-registered 2016 test** ([`docs/preregistration.md`](docs/preregistration.md)): inconclusive, because 2016 (all fitcal files) yields only 5–6 events.

All decisions, in the order they were made, are in [`docs/decisions.md`](docs/decisions.md).

## Origin and attribution

This project builds on the original analysis in [Gyakobo/STEVE](https://github.com/Gyakobo/STEVE) (pinned at commit `c18cd2d`). That work was done at NJIT's Center for Solar-Terrestrial Research under NSF GEM award 2225972, guided by Dr. Gareth Perry and Dr. Lindsay Goodwin, with Swarm (and SuperDARN) event selections by Harsh Panwar. Its results were presented at CEDAR 2023 (poster MDIT-3) and AGU Fall Meeting 2022–2023. The original repository is used read-only and is never modified here.

## Why a re-examination

An audit of the original code and its archived outputs (`experiments/00_legacy_audit.py`) found:

- Swarm timestamps were converted to epoch seconds with the local (US Eastern) clock, so every Swarm match is 3.5–5.5 h before its PFISR peak; no true conjunction was tested.
- The final event table has 189 rows but 45 distinct events.
- The "MLT" axis was local clock time minus 7 h 45 min; PFISR's 0 MLT is about 11 UT.
- The detector's "3.5σ" is the step size of a hysteresis peak finder over a whole experiment, not a significance level.

See `docs/decisions.md` for the staged plan and every methodological decision.

## Layout

```
configs/          experiment settings (YAML)
data/raw/         downloaded files (not in git)
data/metadata/    original input list, download manifest
src/              library code
  legacy_detection.py   faithful port of the original detector (do not "fix")
  pfisr_io.py           PFISR fitted-file reader (full and stripped layouts)
  data_acquisition.py   AMISR / Madrigal download with manifest
experiments/      numbered, runnable scripts; each writes to results/
results/          CSV outputs
tests/            pytest
docs/             decisions log, pre-registration, README figures
models/           trained neural network (ssl_mae.pt)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest

# audit of the original outputs (needs only the original repo)
git clone https://github.com/Gyakobo/STEVE legacy/STEVE && git -C legacy/STEVE checkout c18cd2d
python experiments/00_legacy_audit.py --legacy legacy/STEVE

# stage 1: data (try one file first)
python src/data_acquisition.py amisr --limit 1
python src/data_acquisition.py amisr --all

# stage 1b: screen files with the coded validity rules
python experiments/02_screen_files.py --raw data/raw/amisr
python src/data_acquisition.py amisr --all --screen-only \
    --list data/metadata/pfisr_dropped_2014_2016.txt   # validate against manual rejects

# stage 2: rerun the original detector and compare
python experiments/01_legacy_rerun.py --raw data/raw/amisr --alt 275 \
    --legacy legacy/STEVE/New_API/excel_files/Dataset_2014-2016.xlsx
```

## Stages 3 onward

```bash
python experiments/05_stage3_detect.py   # corrected detector, 2014-2015
python experiments/06_stage3_sectors.py  # sector rates, bootstrap, MLT figure
python experiments/07_stage4_sensitivity.py  # one-at-a-time threshold sensitivity
python experiments/08_stage4_injection.py    # injection-recovery, false-alarm rate
python experiments/09_z_diagnostics.py       # sample-level z distribution, dips vs rises
python experiments/10_stage7_confirmatory.py --unlock-holdout  # pre-registered 2016 test, run once
python experiments/11_rates_by_product.py    # exploratory: rate by integration and product
python experiments/12_isolation_forest.py    # Isolation Forest vs detector, same alarm budget

# neural model (see requirements-ml.txt for the GPU build of PyTorch)
python experiments/13_build_windows.py       # 2 h windows, 10 channels, all years
python experiments/14_train_ssl.py           # self-supervised model: 2014-2015 nights, 20% held out
python experiments/15_train_classifier.py --labels data/labels/steve_events.csv  # once labels exist
python experiments/16_kp_check.py            # anomaly score vs GFZ Kp index
python experiments/17_readme_figures.py      # README figures and model parameter table
python experiments/18_poster_mlt_figures.py  # the poster's MLT layout for each method
python experiments/19_weight_figures.py       # weight heatmaps and what training changed
```

## Data

**Radar data.** PFISR (Poker Flat Incoherent Scatter Radar, Alaska; operated by SRI International for the US National Science Foundation) long-pulse fitted data files, downloaded from SRI's AMISR database, [data.amisr.com](https://data.amisr.com), at `database/dbase_site_media/PFISR/Experiments/<experiment>/DataFiles/<file>`. The same archive and file names were used in the original 2022–2023 analysis; all files were downloaded again (December 2026) and logged with checksums in [`data/metadata/manifest.csv`](data/metadata/manifest.csv).

| | |
| --- | --- |
| Files | 836 experiments: the original analysis's 767-file list plus 69 files used only for its 275 km table ([`data/metadata/pfisr_stage2_inputs.txt`](data/metadata/pfisr_stage2_inputs.txt)) |
| Years | 2014 (141 files), 2015 (255), 2016 (440) |
| Integration | 5 min (504), 1 min (293), 3 min (39) |
| Product | fitcal (574), cal (218), plain (44) |
| Volume | 84.6 GB |
| Used | field-aligned beam (code 64157), range gates nearest 240 km (239–242 km) and 275 km (264–286 km) |
| Quantities | ion and electron temperature (Ti, Te), electron density (Ne), their fit uncertainties, fit quality |
| Validation set | 933 further 2014–2016 experiments that the original analysis dropped by hand, downloaded, screened and deleted to test the coded screening rules |

**Derived data.** 25,680 two-hour windows (5-min grid, 10 measured channels) built by `experiments/13_build_windows.py`, kept locally in `data/processed/` (not in git).

**Geomagnetic index.** Kp from GFZ Potsdam ([kp.gfz-potsdam.de](https://kp.gfz-potsdam.de)), CC BY 4.0; Matzka et al. (2021), Space Weather, doi:10.1029/2020SW002641. Used only to check the network, never as input.

**Not used.** The Swarm and SuperDARN selections of the original analysis, and its archived spreadsheets, which serve only as a comparison target.

## License

MIT (code). Data remain under their providers' terms.
