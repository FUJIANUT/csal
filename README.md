# CSAL: Multimodal NER Backbone Audit Code

This repository contains the minimal code and lightweight result data for a
controlled audit of multimodal fusion for Twitter multimodal named entity
recognition (MNER). It intentionally excludes manuscript files, PDFs, generated
figures, raw training logs, and model checkpoints.

## What Is Included

- `data_utils/`: CoNLL readers and text/image/caption dataset wrappers.
- `models/`: text-only CRF, gated image fusion, caption-bridged ASCG, co-attention,
  HGAT, and hybrid/contrastive variants.
- `scripts/`: training, caption generation, statistical analysis, GDI analysis,
  and compact plotting utilities.
- `results/backbone/`: lightweight backbone-ladder summary CSV/JSON and TOST
  power-analysis output.
- `results/gates/`: per-sample learned-gate values and Gate Degeneracy Index
  summaries.

## Data

The Twitter-2015 and Twitter-2017 MNER datasets are not redistributed here.
Use the standard UMT-format data and images, then organize them as:

```text
data/
  twitter2015/{train,valid,test}.txt
  twitter2017/{train,valid,test}.txt
  images/twitter2015/*.jpg
  images/twitter2017/*.jpg
```

Generated captions should be placed under:

```text
data/captions/twitter2015.jsonl
data/captions/twitter2017.jsonl
```

Each JSONL row should contain `img_id` and `caption`.

## Environment

Install PyTorch separately for your CUDA runtime, then install the remaining
dependencies:

```bash
pip install -r requirements.txt
```

Example CUDA 12.1 setup:

```bash
pip install torch==2.3.1 torchvision==0.18.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Main Training Commands

Run commands from the repository root.

```bash
# Text-only CRF
python scripts/train_bert_crf.py --dataset twitter2017 --seed 42 \
  --epochs 12 --batch_size 32 --lr 5e-5 --output_dir outputs/bertcrf_seed42

# Gated image fusion
python scripts/train_bert_resnet_gated.py --dataset twitter2017 --seed 42 \
  --epochs 12 --batch_size 24 --lr 5e-5 --output_dir outputs/gated_seed42

# Caption-bridged ASCG
python scripts/train_ascg_mner.py --dataset twitter2017 --seed 42 \
  --epochs 12 --batch_size 16 --lr 5e-5 --lambda_kl 0.3 \
  --output_dir outputs/ascg_seed42

# Adaptive co-attention
python scripts/train_coattn.py --dataset twitter2017 --seed 42 \
  --epochs 12 --batch_size 24 --lr 5e-5 --output_dir outputs/coattn_seed42
```

Use seeds `42 123 456 789 1024` for the five-seed protocol.

## Analysis

If you regenerate raw logs under `outputs_backbone/`, rerun the backbone audit:

```bash
python scripts/dose_response_analysis.py --outputs_dir outputs_backbone \
  --dataset twitter2017 --out_dir results/backbone
python scripts/tost_power_analysis.py
```

To recompute GDI from the included per-sample gate CSVs:

```bash
python scripts/gate_degeneracy_index.py
```

The repository ships only compact summaries and per-sample gate CSVs. Large
checkpoints and raw logs are intentionally omitted to keep the release minimal.
