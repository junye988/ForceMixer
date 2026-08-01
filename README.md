# ForceMixer

PyTorch implementation of ForceMixer with a minimal HMC training example.

## Installation

Python 3.10 or later is required.

```bash
bash setup.sh
```

`setup.sh` installs PyTorch 2.8.0 from the CUDA 12.8 wheel index used by the reference environment, then installs the remaining packages from `requirements.txt`. An existing matching PyTorch installation is retained. For a different wheel build, override the setup variables:

```bash
TORCH_FLAVOR=cpu bash setup.sh
TORCH_VERSION=2.8.0 TORCH_FLAVOR=cu126 bash setup.sh
```

Alternatively:

```bash
python -m pip install torch==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python demo_train.py --config config/default.yaml --check
```

## Python API

```python
from model import EEGPatchSocialForceGatedValueQueryPoolClassifier
```

## HMC data

The demo reads the processed HMC split without additional waveform preprocessing. Set `data.path` in `config/default.yaml` to the processed dataset root:

```text
hmc_processed_100hz/
├── train/
│   └── *.pkl
├── eval/
│   └── *.pkl
└── test/
    └── *.pkl
```

Each pickle file must contain a mapping with:

- `X`: a two-dimensional signal array with shape `[channels, time]`;
- `y`: one integer class label.

If present, `ch_names` is retained in the processed file but is not consumed by ForceMixer.

## Training demo

```bash
python demo_train.py --config config/default.yaml
```

The data path, device, and epoch count can be overridden from the command line:

```bash
python demo_train.py \
  --config config/default.yaml \
  --data-path /path/to/hmc_processed_100hz \
  --device cuda:0 \
  --epochs 10
```

The best validation checkpoint and training history are written to `training.output_dir`.

## Repository structure

```text
ForceMixer/
├── model/
│   ├── __init__.py
│   ├── model.py
│   ├── tokenizer.py
│   └── layers.py
├── config/
│   └── default.yaml
├── demo_train.py
├── model_source_sha256.json
├── requirements.txt
└── setup.sh
```

The files under `model/` use package-relative imports and generic module names. Model classes, layers, parameters, and computations are unchanged from the source implementation. Their hashes are recorded in `model_source_sha256.json` and can be verified with:

```bash
python demo_train.py --config config/default.yaml --check
```

## Data Availability

The datasets used in the ForceMixer experiments are available from their original providers:

- [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/)
- [NinaPro DB1](https://ninapro.hevs.ch/instructions/DB1.html)
- [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/)
- [Haaglanden Medisch Centrum Sleep Staging Database (HMC)](https://physionet.org/content/hmc-sleep-staging/1.1/)
- [ISRUC-Sleep, Cohort III (ISRUC-S3)](https://sleeptight.isr.uc.pt/?page_id=48)
- [Temple University Hospital Abnormal EEG Corpus (TUAB)](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/index.shtml) (access request required)
- [Chapman-Shaoxing-Ningbo ECG Database](https://physionet.org/content/ecg-arrhythmia/1.0.0/)

The datasets are not redistributed in this repository. Please follow the license and access requirements specified by each provider. Dataset-specific preprocessing scripts included in this repository are located under `preprocessings/`.
