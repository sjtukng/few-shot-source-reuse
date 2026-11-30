# Measuring same-source validation optimism in few-shot image classification

This repository contains the code for the matched support-substitution study, its prediction diagnostics and calibration controls, and the independent HOSO-Adapter comparison on COCO.

## Running the analyses

Use Python 3.10 or compatible, NumPy, and Matplotlib. The score-based workflows expect the study's companion reproduction materials. Copy the authorized inputs into a working copy of this repository, preserving their paths. The required study inputs include scores/, evidence/, source_eligibility.json, and the frozen inputs and run receipts under adapter/. The checked-in inputs.json records the expected historical score fingerprints. The scripts validate fingerprints before replay where the original protocol provides them.

Run the commands in order from the repository root.

~~~sh
python -B replay.py
python -B identity.py
python -B diagnose_predictions.py
python -B summarize_adapter.py
mkdir manuscript
python -B generate_manuscript_assets.py --figure
~~~

Create manuscript/ only if the directory is absent. The final command writes regenerated LaTeX tables and the vector figure there.

## Experiment code

- adapter/ contains the independent fixed-feature HOSO-Adapter implementation, its evaluation protocol, the COCO allocation code, and a helper that retrieves the frozen JPEGs and checks their fingerprints. Training requires PyTorch with CUDA, Pillow, and OpenAI CLIP. It uses the matching RN50 checkpoint.
- archived/ contains the historical preprocessing, model evaluation, and calibration code with its study configurations. Run historical experiments in a scratch copy using the data layout expected by each archived script.
- source_eligibility.py checks repeat-view eligibility using the initial medical inventory. It expects the original inventory module on the Python path.

Original images and model checkpoints are distributed by the dataset and model providers. The companion reproduction materials hold the study-specific manifests, scores, predictions and run receipts.

See the original providers for input access and citations. [NIH ChestX](https://nihcc.app.box.com/v/ChestXray-NIHCC) · [HAM10000](https://doi.org/10.7910/DVN/DBW86T) · [COCO](https://cocodataset.org/#download) · [OpenAI CLIP](https://github.com/openai/CLIP) · [HOSO-Adapter](https://arxiv.org/abs/2603.04341)
