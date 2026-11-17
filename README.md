# Fast Scalable Generative AI Surrogates for Parton-to-Reconstructed Jet Simulation

Code, trained checkpoints and figures for the paper *Fast Scalable Generative AI Surrogates for Parton-to-Reconstructed Jet simulation on QCD CMS Open Data*.

Two conditional generative surrogates, a Conditional Flow Matching (CFM) model and a Mixture Density Network (MDN), map a hard-process parton (p_T, η, φ, flavour) and the event's pileup to the four-vector of its reconstructed jet. Both are trained on CMS Open Data QCD simulation (record 63168, 50 ≤ p_T^parton < 1000 GeV) and applied without retraining to Z → qq̄ (record 74912). Two ablations vary the CFM noise-to-target coupling (independent, minibatch OT, binned OT, conditional OT) and the network backbone of both families.

## Setup

```bash
conda env create -f environment.yml      # or: bash Scripts/setup_env.sh
conda activate hep_surrogates
```

PyTorch 2.13 with CUDA 13.2 wheels; training and evaluation run in FP32. One full evaluation needs about 18 GB of RAM.

## Data

```bash
bash Data/Root_files/download_root.sh       # QCD, record 63168
python Data/root2par_dataset_gen_flat.py    # -> Data/dataset/PJ_dataset_qcd_flat_15to7000.parquet
bash Data/Root_files/download_root_zqq.sh   # Z -> qq, record 74912 (zero-shot test only)
python Data/root2par_dataset_gen_zqq.py     # -> Data/dataset/PJ_dataset_zqq_ht200to400.parquet
```

## Using the trained models

```python
import sys
sys.path[:0] = ["Surrogates/CFM", "Surrogates"]   # "Surrogates/MDN" for the MDN
from inference import load_checkpoint, generate_jets

model, stats, _ = load_checkpoint(
    "artifacts/Surrogates/Output/CFM/Experiments/baseline/seed_1_b16384/best_model.pt", device="cuda")
jets = generate_jets(model, parton_pt, parton_eta, parton_phi, parton_mass, pdg_id, stats,
                     device="cuda", n_samples=10)   # dict: jet_pt, jet_eta, jet_phi, jet_mass
```

Pileup (`nTrueInt`) is drawn from the training profile unless `nTrueInt_override` is given. Use one model family per Python process: both define the modules `inference`, `model` and `train`.

## Reproducing the study

```bash
bash Scripts/run_all.sh                    # train and evaluate every run, then the comparison tables
python Experiments/run_analysis.py --all   # noise floors, jet-physics tests, extrapolation, Z -> qq, figures
```

`run_all.sh` skips finished runs and resumes interrupted ones from `last.pt`. The run configs are in `Experiments/configs/` (written by `Scripts/gen_configs.sh`), and a run's identity is the hash of its merged config. `Scripts/make_smoke_data.py` with `SMOKE=1` gives a small end-to-end test. On one RTX 5060 Ti a CFM MLP run takes about 37 min including evaluation, a CFM run with an OT coupling about 80 min and an MDN run 30 to 40 min.

## Released artifacts

`artifacts/` holds the 48 trained runs (three seeds each, except conditional OT at β = 0.6, 20 and 65 with seed 1 only), in the layout the code reads:

```
artifacts/Surrogates/Output/{CFM,MDN}/Experiments/<study>/seed_<s>_<tag>/
    best_model.pt    weights, config, train-split standardisation (and the CFM noise prior)
    metrics.json     test-set evaluation
    losses.json      training and validation curves
    figures/         per-run diagnostic plots
artifacts/Results/variants/figures/   variant comparison (Experiments/compare_variants.py)
artifacts/Results/analysis/figures/   analysis figures (Experiments/run_analysis.py)
```

Studies: `baseline` (MDN and CFM, plain MLP), `coupling` and `coupling_cot` (CFM couplings), `backbone` (CFM and MDN backbones; `swiglu_w360` is the CFM SwiGLU without normalisation, which does not train). Each checkpoint is the epoch with the lowest validation loss. The optimizer state was removed, so a checkpoint's sha256 differs from `checkpoint_sha256` in its `metrics.json`.

Set `ARTIFACT_ROOT=artifacts` to run the code on these outputs, for example `ARTIFACT_ROOT=artifacts python Experiments/compare_variants.py` to rebuild the comparison tables. Analysis items that need evaluation samples redraw them from the checkpoints and the dataset (`run_analysis.py --item eval_samples`, GPU).

## License

MIT, see [LICENSE](LICENSE).
