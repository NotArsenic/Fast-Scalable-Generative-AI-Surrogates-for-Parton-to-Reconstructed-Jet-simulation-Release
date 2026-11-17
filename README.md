# Fast Scalable Generative AI Surrogates for Parton-to-Reconstructed Jet Simulation

This repository has the code, the trained models and the figures of the paper "Fast Scalable Generative AI Surrogates for Parton-to-Reconstructed Jet simulation on QCD CMS Open Data".

The paper presents two models that map a hard-process parton directly to its reconstructed jet. One is a Conditional Flow Matching (CFM) model and the other a Mixture Density Network (MDN). Each takes the parton's p_T, η, φ and flavor and the pileup of the event, and returns the four-vector of the jet. They are trained on CMS Open Data QCD simulation (record 63168) with 50 ≤ p_T^parton < 1000 GeV. The same models are then applied, without retraining, to Z → qq̄ events (record 74912). Two ablations change the noise-to-target coupling of the CFM and the network backbone of both models.

## Installation

```bash
conda env create -f environment.yml
conda activate hep_surrogates
```

`Scripts/setup_env.sh` does the same and also checks that PyTorch can run a CUDA kernel. The environment pins PyTorch 2.13 with CUDA 13.2. Everything runs in FP32. Evaluating one model on the full test set needs about 18 GB of RAM.

## Data

```bash
bash Data/Root_files/download_root.sh       # QCD sample, record 63168
python Data/root2par_dataset_gen_flat.py    # writes Data/dataset/PJ_dataset_qcd_flat_15to7000.parquet
bash Data/Root_files/download_root_zqq.sh   # Z -> qq sample, record 74912
python Data/root2par_dataset_gen_zqq.py     # writes Data/dataset/PJ_dataset_zqq_ht200to400.parquet
```

The Z → qq̄ sample is only used for the zero-shot test.

## Sampling jets with a trained model

```python
import sys
sys.path[:0] = ["Surrogates/CFM", "Surrogates"]   # use "Surrogates/MDN" for the MDN
from inference import load_checkpoint, generate_jets

model, stats, _ = load_checkpoint(
    "artifacts/Surrogates/Output/CFM/Experiments/baseline/seed_1_b16384/best_model.pt", device="cuda")
jets = generate_jets(model, parton_pt, parton_eta, parton_phi, parton_mass, pdg_id, stats,
                     device="cuda", n_samples=10)
```

`jets` is a dictionary with the keys `jet_pt`, `jet_eta`, `jet_phi` and `jet_mass`. The pileup of each jet is drawn from the training distribution unless `nTrueInt_override` is given. The CFM and MDN code both have modules called `inference`, `model` and `train`, so load only one of the two in a Python process.

## Reproducing the paper

```bash
bash Scripts/run_all.sh                    # trains and evaluates all 48 runs and builds the comparison tables
python Experiments/run_analysis.py --all   # noise floors, physics tests, extrapolation, Z -> qq, tables and figures
```

`run_all.sh` skips runs that have finished and resumes an interrupted run from its last epoch. The run configurations are in `Experiments/configs/`, and each run is identified by the hash of its merged configuration. On one RTX 5060 Ti a CFM run with the MLP backbone takes about 37 minutes including its evaluation. A CFM run with an optimal-transport coupling takes about 80 minutes and an MDN run 30 to 40 minutes. For a short test of the whole chain, write a small sample with `Scripts/make_smoke_data.py` and run with `SMOKE=1`.

`run_analysis.py` writes every number of the analysis to `Results/analysis/numbers.json`, its tables to `Results/analysis/tables/` (`T1_families`, `T2_backbones`, `T3_couplings`, `T_physics_core`, `T_zero_shot` and more) and its figures to `Results/analysis/figures/`.

## Released runs

`artifacts/` contains the 48 trained runs. Each configuration has three seeds, except conditional OT at β = 0.6, 20 and 65, which has seed 1 only. The files are laid out the way the code expects them.

```
artifacts/Surrogates/Output/{CFM,MDN}/Experiments/<study>/seed_<s>_<tag>/
    best_model.pt    model weights, configuration, train-split standardization, CFM noise prior
    metrics.json     evaluation on the test split
    losses.json      training and validation curves
    figures/         diagnostic plots of the run
artifacts/Results/variants/figures/   comparison of the variants (Experiments/compare_variants.py)
artifacts/Results/analysis/figures/   figures of the analysis (Experiments/run_analysis.py)
```

The `baseline` runs are the MDN and the CFM with a plain MLP. `coupling` and `coupling_cot` hold the CFM couplings and `backbone` the other backbones of both models. `swiglu_w360` is the CFM SwiGLU without normalization, which does not train. Every checkpoint is the epoch with the lowest validation loss. The optimizer state was removed to keep the files small, so the sha256 of a checkpoint is not the `checkpoint_sha256` recorded in its `metrics.json`.

To run the code on these outputs, set `ARTIFACT_ROOT=artifacts`. For example, `ARTIFACT_ROOT=artifacts python Experiments/compare_variants.py` rebuilds the comparison tables.

## Evaluation samples

The analysis steps that work on samples read `eval_samples.npz` and `eval_samples.json` from each run folder. These files take 2.4 GB, so they are attached to the [v1.0 release](https://github.com/NotArsenic/Fast-Scalable-Generative-AI-Surrogates-for-Parton-to-Reconstructed-Jet-simulation-Release/releases/tag/v1.0) instead of the repository, as six archives, one per model and study. For each run they hold one sample per test jet and the 50 samples per jet on the first 50,000 test jets that the CRPS is computed from. Download the archives and `eval_samples.sha256` into the repository root and unpack them there:

```bash
gh release download v1.0 -R NotArsenic/Fast-Scalable-Generative-AI-Surrogates-for-Parton-to-Reconstructed-Jet-simulation-Release
sha256sum -c eval_samples.sha256
for f in eval_samples_*.tar.gz; do tar -xzf "$f"; done
```

The files then sit next to the checkpoints under `artifacts/`. 44 of the 48 runs have samples. The three CFM SwiGLU runs without normalization did not train, and seed 3 of the CFM SwiGLU with LayerNorm has no sample file, so the sample-based results for that model use seeds 1 and 2.

Each sample file records the hash of the original checkpoint, before the optimizer state was removed. For this reason `--item eval_samples`, and with it `--all`, treats the downloaded files as out of date and draws them again on the GPU. To work from the downloaded samples, run the other analysis steps by name with `--item`, which can be given more than once. `--list` prints the steps in order.

## Tests

```bash
python -m pytest tests/
```

The tests load and sample every released checkpoint and check the network sizes. They recompute from `artifacts/` the entries of the paper's family, coupling and backbone tables that follow from the released runs, and they check the compute totals and the sampling speeds. The end-to-end training test runs only when the smoke sample from `Scripts/make_smoke_data.py` is present.

## License

MIT, see [LICENSE](LICENSE).
