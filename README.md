# camels-lookahead

Code, analysis protocol and results for

> Lin, X. (2026). *Does look-ahead in CAMELS climate attributes inflate LSTM streamflow benchmarks? An equivalence study with a pre-specified protocol.* Manuscript in preparation for *Environmental Modelling & Software*.

The CAMELS-US climate attributes (Addor et al., 2017) are computed over water years 1990–2009, which contains the test period of the standard LSTM benchmark split (Kratzert et al., 2019). This repository trains a benchmark-scale LSTM (two layers, 256 hidden units; the benchmark model of Kratzert et al. has one layer) on 531 basins with official, training-period, test-period or no climate attributes, and measures the effect on test performance against a pre-specified equivalence margin of ±0.01 for the median per-basin difference in NSE.

**Main result (benchmark split, 5-seed ensembles):** official minus training-period attributes, median basin ΔNSE = +0.0024 (95% bootstrap CI 0.0011 to 0.0044 over basins; −0.0003 to 0.0055 when seeds are resampled as well). Both positive controls failed their criterion (the pre-specified one for E; for G, one added after the pre-specified results were known, deviation 2). Exploratory static-pathway controls: removing all static attributes, −0.090 (−0.099 to −0.076); permuting attribute vectors among basins, −0.0014 (−0.0043 to 0.0016). See the paper for interpretation.

## Contents

```
PROTOCOL.md                 pre-specified protocol (Chinese, authoritative) with deviation log
PROTOCOL_en.md              English translation
code/
  experiment.py             splits, attribute configurations A–I, hyperparameters
  download_camels.py        fetch CAMELS v1.2 from Zenodo (MD5-checked)
  build_dataset.py          per-basin daily arrays (Daymet forcings, PET, streamflow)
  camels_attrs.py           climate indices following Addor et al. (2017)
  validate_attrs.py         check recomputed indices against the official ones
  build_attrs.py            attribute tables for every split × configuration A–G
  build_attrs_h.py          tables for H and I, derived from S1_B (deviation 3)
  train.py                  one LSTM run (checkpoints every epoch, resumable)
  run_all.py                all 57 runs in protocol order (resumable)
  metrics.py                NSE, KGE, FHV, FLV
  analyze.py                pre-specified analysis -> results/analysis.json
  analyze_g.py              exploratory positive control G − F (deviation 2)
  analyze_h.py              exploratory static-pathway controls H − B, I − B (deviation 3)
  analyze_seeds.py          exploratory basins × seeds bootstrap (deviation 3; --h for H, I)
  analyze_posthoc.py        post hoc volume-bias diagnostic, not part of any protocol
  figures.py                figures of the paper
data/attrs/                 attribute tables used as model inputs (derived from CAMELS, CC BY 4.0)
data/raw/basin_list_531.txt the 531 basins of Kratzert et al. (2019)
results/                    analysis outputs, per-basin ensemble metrics, attribute validation
logs/protocol_freeze*.sha256  file hashes recorded when the protocol was frozen and at each deviation
reproduce.sh                full pipeline
```

Code comments and the protocol are written in Chinese; identifiers, outputs and this README are in English.

## Configurations

| Config. | Climate indices | Runoff signatures | Runs |
|---|---|---|---|
| A | official (WY1990–2009) | – | S1 seeds 1–5, S2 seeds 1–3 |
| B | training period | – | S1 1–5, S2 1–3 |
| C | none | – | S1 1–5, S2 1–3 |
| D | test period | – | S1 1–5, S2 1–3 |
| E | official | official window | S1 1–5 (pre-specified positive control) |
| F | training period | training period | S1 1–5 |
| G | training period | test period | S1 1–5 (exploratory, deviation 2) |
| H | – (no static attributes at all) | – | S1 1–5 (exploratory, deviation 3) |
| I | B's 27 attributes, vectors permuted among basins | – | S1 1–5 (exploratory, deviation 3) |

S1: train 1999-10-01 to 2008-09-30, test 1989-10-01 to 1999-09-30 (benchmark). S2: train 1989-10-01 to 1999-09-30, test 1999-10-01 to 2009-09-30.

## Reproducing

```bash
pip install -r requirements.txt
./reproduce.sh
```

`reproduce.sh` lists the steps. Training a run takes about 7.5 h on a single 8 GB NVIDIA GPU when three runs share it. `run_all.py` uses CUDA if available and otherwise Apple MPS. To run `train.py` directly, pass `--device cuda|mps|cpu` (its default is `mps`). Runs resume from the last completed epoch after an interruption, with all random-number-generator states restored. GPU training is not bit-for-bit deterministic, so retrained models reproduce the results only up to seed-level variation; the statistics are reproduced exactly from the archived predictions.

**Checking the statistics without retraining.** The test-period predictions of all 57 runs (`<split>_<config>_<seed>.npz`, array `pred` of shape basins × days, plus a JSON with hyperparameters and the training log) are archived on Zenodo, https://doi.org/10.5281/zenodo.24794134. Unpack them into `results/runs/`, run steps 1–3 of `reproduce.sh` (needed for the observations), then `python code/analyze.py`, `python code/analyze_g.py`, `python code/analyze_h.py` `python code/analyze_seeds.py` (with and without `--h`) and `python code/analyze_posthoc.py`. The outputs should match the corresponding files in `results/` exactly. `SHA256SUMS` in the archive lists the checksum of every prediction file.

## Analysis protocol

`PROTOCOL.md` (Chinese original; English translation in `PROTOCOL_en.md`) was frozen before any comparison between configurations was computed. It was not lodged with a public registry and this repository was made public only after the pre-specified results were known, so the timing of the original protocol rests on the hash records below. Three deviations are recorded at its end:

- Deviation 1, made before any comparison, restored the benchmark hidden size, batch size and samples per epoch.
- Deviation 2, made after the pre-specified results were known, added the exploratory configuration G.
- Deviation 3, made after an internal review, added a two-level (basins × seeds) bootstrap (`code/analyze_seeds.py`) and the static-pathway controls H (no static attributes) and I (attribute vectors permuted among basins) (`code/build_attrs_h.py`, `code/analyze_h.py`). It was pushed to the public branch `revision/pre-review-fixes` on 24 November 2026, before any H or I run was started. The ten H and I runs finished on 4 December 2026. Result: H − B = −0.090 (95% CI −0.099 to −0.076), meeting the sensitivity criterion; I − B = −0.0014 (−0.0043 to 0.0016), inside ±0.01, supporting the basin-identifier reading. The two-level interval for H − B and I − B (`analyze_seeds.py --h`) was added after these results, only to report Table 2 uniformly.

The hash files in `logs/` record the protocol, code and attribute tables at each stage. To check that the current files match the last recorded state:

```bash
grep -v '^#' logs/protocol_freeze_dev3.sha256 | shasum -a 256 -c
```

Two files changed after that record and are expected to fail the check: `code/figures.py` (figure layout, and the H and I rows of Fig. 3) and `code/analyze_seeds.py` (the `--h` option, added after the H and I results; its default output is unchanged byte for byte). Neither affects any pre-specified or deviation-3 computation.

## Data

CAMELS v1.2 (Newman et al., 2015; Addor et al., 2017), Zenodo record 15529996, CC BY 4.0. The derived attribute tables in `data/attrs/` are redistributed under the same licence.

## License

Code: MIT (see `LICENSE`).
