# Data and code: Fluorescence-Informed Surrogate Prediction of Gamma-Ray Buildup in Rare-Earth Hafnates

Archive for the article "Fluorescence-Informed Surrogate Prediction of Gamma-Ray Buildup in Rare-Earth Hafnates", M. Al-Zaatreh and H. Alsenawi, submitted to Nuclear Engineering and Technology.
Contact: mohammad.alzaatreh@gmail.com. The manuscript is not part of this repository.

## Files (release v8)

Release v8 adds the calculations made for the reviewers of the revised manuscript (December 2026). The three v6 tarballs are unchanged and keep their checksums, and all four tarballs are attached to release v8; the new work is in the fourth tarball.

| File | Contents |
|---|---|
| `hafnate_surrogate_code_v6.tar.gz` | `AI_Haphinate/`: analysis, surrogate, fluorescence-reference and figure scripts, material manifest |
| `hafnate_surrogate_validation_v6.tar.gz` | `AI_Haphinate/validation/`: protocols, registrations and amendments, evaluation outputs, labels, frozen models, predictions |
| `hafnate_surrogate_geant4_runs_v6.tar.gz` | `BF/runs/`: Geant4 run records with seed-level results, configurations, response tables and logs |
| `hafnate_surrogate_revision_v8.tar.gz` | Revision calculations: `AI_Haphinate/scripts/revision_NET_20261201_*.py` and their outputs in `AI_Haphinate/validation/revision_NET_20261201/` (density-rule sensitivity, response behind G-P-sized shields and the mean-free-path check of the sphere radius, PenRed comparison of pairs P4, P2 and C2, estimate of the mu_en mixture approximation), and the PenRed run folders `penred_runs/kedge_pair_20261011/` and `penred_runs/kedge_pairs_NET_20261201/` with inputs, logs and batch results. It contains its own per-file manifest, `MANIFEST_revision_v8.sha256` |
| `INDEX.csv` | Every analysis and run directory in the archives, with a short description |
| `SHA256SUMS` | Checksums of the four tarballs; each tarball also contains a per-file SHA-256 manifest |

The tarballs extract into one tree, `AI_Haphinate/`, `BF/runs/` and `penred_runs/`:

```
tar xzf hafnate_surrogate_code_v6.tar.gz
tar xzf hafnate_surrogate_validation_v6.tar.gz
tar xzf hafnate_surrogate_geant4_runs_v6.tar.gz
tar xzf hafnate_surrogate_revision_v8.tar.gz
sha256sum -c SHA256SUMS
sha256sum -c MANIFEST_revision_v8.sha256
```

The revision scripts need the code and validation tarballs. Run them from `AI_Haphinate/`, for example
`PENRED_RUNS=../penred_runs python scripts/revision_NET_20261201_penred.py`; each rewrites its folder under
`validation/revision_NET_20261201/`, and with the archived inputs the outputs are identical to the archived ones.

Source revisions: AI_Haphinate d9fbacc18dc523a90c79cc9b5af442541f00642c for the v6 tarballs (the revision scripts of v8 are later and listed with their checksums in `MANIFEST_revision_v8.sha256`); BF Geant4 application 617d960b43a77595479bd2bd9d73e13060b47229, not archived. The PenRed runs used PenRed 1.15.2 with coherent scattering switched off; the PenRed build is not archived.

## Browsable files in this repository

Besides the release tarballs, the following files can be read directly here. They are extracted from the same
sources as releases v6 and v7 by `AI_Haphinate/scripts/export_repo_files.py`.

| Path | Contents |
|---|---|
| `geant4/seed_results/<run>.csv.gz` | Every seed-level Geant4 result of the article's seed runs, one file per run: track-length EBF and EABF (`EBF_TL`, `EABF_TL`), crossing estimators (`EBF`, `EABF_mat`), uncollided check, relative errors, attenuation coefficient, wall time, with the material, energy folder, seed and run variant. Each seed is 10 000 histories unless `Events` says otherwise. The label of a point is the mean over its seeds and its standard error the standard error of that mean; for the development labels this reproduces `geant4/tables/development_training_data.csv` exactly. |
| `geant4/seed_results/fresh_test_20260930.csv.gz` | Seed values of the fresh-composition test |
| `geant4/tables/` | Label tables used by the network: development training data (40 compositions, 17 energies, 8 depths), held-out labels with predictions, prospective labels, compositions and predictions, the K-edge replication, the La/Gd benchmark against ANS-6.4.3, the Bearden line-energy check and the spread of the residuals about the $Z_\mathrm{eq}$ interpolation at each depth (`zeq_residual_by_depth.csv`, made by `scripts/audit_zeq_spread_20261015.py`) |
| `network/code/AI_Haphinate/` | The network scripts (`scripts/nn_*.py`), the prospective-test script, the fluorescence-reference code (`scripts/fluo_model.py`, `scripts/radial_quadrature.py`, `ml/fluorescence_features.py`), the response-table code, the material manifest and the study policy |
| `network/frozen_models/heldout_evaluation/` | Frozen networks (`*.pt`, PyTorch) and tuned XGBoost models (`*.json`) of the held-out evaluation, with their settings (`*_selection.json`), predictions and SHA-256 manifest; `MLP-DR` is the four-input network |
| `network/frozen_models/prospective_test/` | Inputs, predictions, seed plan and hashes saved before the prospective transport runs |

The Geant4 run folders with macros, logs, configurations and spectra are in the release tarballs only.

## Scope

- Included: the Geant4 and machine-learning work of this article, from 0.1 to 15 MeV and 0.5 to 4 mfp, carried
  out after the BF change that removes coherent scattering from the transport and from the mean-free-path
  attenuation coefficient, the ANS-6.4.3 convention.
- The source code of the BF Geant4 application, including its driver scripts, Geant4 patches and modified G4EMLOW
  files, is not part of this archive; copies of BF driver scripts inside run and registration folders are removed.
  The run records keep the configurations, macros, seeds, logs and results. The BF source is available from the
  author on reasonable request.

## Licence

MIT License, see `LICENSE`. It covers the code, data, models and archives of this repository, including the files of the release tarballs.
