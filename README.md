AI_Materials_Beam_Design
=========================

Overview
--------
This repository contains code to train a Variational Autoencoder (VAE) for generating beam-shaped images and a Multi-Objective Bayesian Optimization (MOBO) training loop that uses a Pareto Set Model (hypernetwork) to propose latent vectors for the VAE. The MOBO process evaluates designs with a custom physics-based objective (Moment of Area) implemented in `momentProblem.py`.

Repository structure
--------------------
- `train_vae.py` - script to train the VAE model and save checkpoints to `output/`.
- `train_MOBO.py` - script to run MOBO training using a pretrained VAE decoder (loads checkpoint from `output/`).
- `model/` - contains model definitions (`vae.py`, `psl_model.py`).
- `mobo/` - MOBO-related modules (GP, acquisition, utilities).
- `momentProblem.py` - computes density and polar moment for a given image.
- `data/` - place to store generated npy/csv datasets and any prepared data.
- `output/` - VAE training outputs (checkpoints, args, logs).
- `moo_outputs/` - MOBO run outputs (images, models, plots, data).

Quick setup
-----------
1. Create a Python virtual environment (recommended):

   python3 -m venv .venv
   source .venv/bin/activate

2. Install dependencies:

   pip install -r requirements.txt

Prepare data and train VAE
--------------------------
1. If you have raw beam image data, place it in `data/` or adjust `train_vae.py` to load your dataset. (Download from: https://vinuniversity-my.sharepoint.com/:f:/r/personal/tung_nd2_vinuni_edu_vn/Documents/Workspace/Projects/%5BCEI%20Flagship%20VUNI.CEI.FS_0007%5D%20AI-enabled%20Advanced%20Materials/2025%20Inverse%20design/Hollow_core_design/raw_pictures/data/first%20run/cross_line_structures?csf=1&web=1&e=r02KOk)


2. Train the VAE:

   python train_vae.py --data-dir data --output-dir output

   After training a model the script saves checkpoints under `output/run_<timestamp>/` (e.g. `best_model.pth`). Note the full path to the checkpoint for MOBO.

Run MOBO (train_MOBO.py)
------------------------
The MOBO script expects a pretrained VAE checkpoint. By default the script uses a hard-coded default path in the `--model-path` argument. To run with your checkpoint:

   python train_MOBO.py --model-path /path/to/output/run_<timestamp>/best_model.pth --output-dir ./moo_outputs --pf-csv batch_processing_moment_results_20250824_030106(in).csv

Important flags:
- `--no-cuda` : Force CPU-only execution.
- `--use_svh` : Enable SVH gradient handling (experimental).
- `--scalar` : Scalarization method, e.g. `ls` or `tch`.
- `--pf-csv` : Optional path to existing Pareto front CSV to overlay on plots. (Download: https://vinuniversity-my.sharepoint.com/:f:/r/personal/tung_nd2_vinuni_edu_vn/Documents/Workspace/Projects/%5BCEI%20Flagship%20VUNI.CEI.FS_0007%5D%20AI-enabled%20Advanced%20Materials/2025%20Inverse%20design/Hollow_core_design/raw_pictures/data/first%20run?csf=1&web=1&e=v0KsTv)

Notes
-----
- The default device in `train_MOBO.py` picks `cuda:4` if available. Change the device selection logic or set `CUDA_VISIBLE_DEVICES` in your environment if you want to use a different GPU.
- The VAE training script and model checkpoint format must include the `args` dict and the `model_state_dict` key to be compatible with `load_model` in `train_MOBO.py`.
- If you see warnings about column parsing when using CSV files, ensure your CSV uses standard numeric formats or update `load_existing_pareto_front`.

Example run
-----------
1. Train VAE (or use existing checkpoint):
   python train_vae.py

2. Run MOBO using the trained decoder:
   python train_MOBO.py --model-path output/run_YYYYMMDD_HHMMSS/best_model.pth --output-dir ./moo_outputs

.gitignore
----------
Add common patterns like `*.pyc`, `__pycache__/`, the virtualenv folder, and data/output directories to `.gitignore`.

Contact
-------
For questions, provide the full traceback and relevant args used to run the script.
