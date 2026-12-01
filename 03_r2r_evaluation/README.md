# GridMM V1-FB · R2R evaluation

Evaluate the full V1-FB navigator using an inference weight file provided separately. The adapter reuses the official GridMM simulator interface, graph navigation, and R2R metric implementation. The reported split defaults to `val_unseen`. The evaluation has no optimizer, annotation-based relevance supervision, or training step.

## Prerequisites

- [GridMM upstream source at 713139f](https://github.com/MrZihan/GridMM/tree/713139f0be045f339bd041a7caefe10b5c4fc6eb).
- The Matterport3D simulator and the R2R assets described by [GridMM](https://github.com/MrZihan/GridMM), plus the BERT base `config.json` used for the checkpoint.
- A Linux CUDA environment with Python 3.8. The archived experiments used PyTorch 1.10.0 + CUDA 11.3 and Transformers 4.12.5. Install the remaining Python dependencies with `python -m pip install -r requirements.txt` from this directory.

Data layout under `--data-root`:

```text
R2R/
  annotations/R2R_val_unseen_enc.json
  annotations/R2R_val_seen_enc.json
  connectivity/scans.txt
  connectivity/<scan>_connectivity.json
  features/pth_vit_base_patch16_224_imagenet.hdf5
  features/depth.hdf5
  features/clip_p32.hdf5
  features/viewpoint_info.json
```

The encoded annotation file for the selected split is sufficient. Build MatterSim and add its build directory to `PYTHONPATH`. The inference adapter uses token validity masks derived from the encoded instruction tokens.

## Evaluate a checkpoint

Run from `03_r2r_evaluation/` and change the example paths to your local paths.

```bash
git clone https://github.com/MrZihan/GridMM.git GridMM-upstream
git -C GridMM-upstream checkout --detach 713139f0be045f339bd041a7caefe10b5c4fc6eb
python prepare_eval.py --upstream GridMM-upstream --work-dir gridmm-eval
```

The preparation script checks the upstream file hashes before creating the workspace. An already extracted archive from the same commit can also be passed to `--upstream`.

```bash
export PYTHONPATH=/path/to/Matterport3DSimulator/build${PYTHONPATH:+:$PYTHONPATH}
CUDA_VISIBLE_DEVICES=0 python eval_r2r.py \
  --work-dir gridmm-eval --data-root /path/to/datasets \
  --bert-config /path/to/bert-base/config.json \
  --weights /path/to/v1fb_r2r_inference.pt \
  --smoke
```

The smoke check runs one four-instruction batch and confirms that the navigator returns predictions. Remove `--smoke` to evaluate the selected split, and use `--output val_unseen.json` to save the measured metrics. One GPU processes the three data partitions in turn, using batch size 4. The evaluator verifies instruction coverage before reporting NE, SR, SPL, nDTW, SDTW, and CLS.

The weight file should contain the navigator state dictionary or an inference export containing a `state_dict` entry and an optional `seed` entry. Use `--seed` to set the evaluation seed explicitly. The evaluator loads weights strictly. A full evaluation measures the result for one supplied weight file.
