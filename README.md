# Multiscale Scientific Machine Learning Needs Scale-Resolved Evaluation and Design

There are three experiments: synthetic systems, sea-surface temperature (SST) and GNSS ground displacement. The SST and GNSS data are included in `data/`.

## Requirements

```bash
pip install -r requirements.txt
```

## Run

From the repository root:

```bash
# Synthetic
python synthetic/test_bbce.py
python synthetic/fig_equal_rmse.py
python synthetic/fig_energy_flip.py
python synthetic/fig_horizon.py

# SST simpler baselines and model variants
python sst/run_references.py
python sst/run_stage1.py shred
python sst/run_ablations.py capacity_loss  # also: slow_state, fast_part, more_stages, 8_sensors

# SST
python sst/run_shred.py                    # also: run_deeponet.py, run_senseiver.py
python sst/analysis/make_paper_figs.py
python sst/analysis/band_significance.py

# GNSS
python gnss/run_shred.py                   # also: run_deeponet.py, run_senseiver.py
python gnss/analysis/make_paper_figs.py
```

Run the blocks in order - the training scripts before the analysis scripts. The analysis reads the newest finished run of each name. Each runner trains three sensor layouts (seeds).

## Output

Everything is written to `outputs/<experiment>/`:

- tables and numbers as `.txt`;
- figures in `figures/`;
- training runs in `runs/`.