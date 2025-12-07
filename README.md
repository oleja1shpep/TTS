# Text-To-Speech with PyTorch

<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

## About

This repository contains a model for generating audio from text. The model was trained on LJSpeech dataset.

## Installation

Follow these steps to install the project:

0. (Optional) Create and activate new environment using [`conda`](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html) or `venv` ([`+pyenv`](https://github.com/pyenv/pyenv)).


   ```bash
   # create env
   conda create -n project_env python=PYTHON_VERSION

   # activate env
   conda activate project_env
   ```

1. Install all required packages

   ```bash
   pip install -r requirements.txt
   ```

2. Install `speechbrain` model for inference

   ```
   git clone https://github.com/speechbrain/speechbrain.git
   cd speechbrain
   pip install --editable .
   cd ..
   ```

3. Load model checkpoints

   ```
   mkdir pretrained
   gdown https://drive.google.com/uc?id=1HsPRh5tB3A-n42X2F3Keycth5_wi7k_a -O pretrained/model_best.pth
   ```

## How To Use

To train a model, run the following command:

```bash
python3 train.py -cn=train HYDRA_CONFIG_ARGUMENTS
```

Where `CONFIG_NAME` is a config from `src/configs` and `HYDRA_CONFIG_ARGUMENTS` are optional arguments.

To run inference (synthesize audio from transcriptions or re-synthesize audio):

```bash
python3 synthesize.py \
inferencer.inputs_dir="path/to/transcriptions/dir" \
inferencer.outputs_dir="path/to/output/dir" \
inferencer.resynthesize=False \ # if True - resynthesizes audio in inputs_dir
inferencer.save_mel=False # if True - saves target and pred Mel spectrograms in outputs_dir/spectrograms
```

## Credits

This repository is based on a [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
