# AfriSignEncoder — African Sign Language Data Pipeline

Remote-first manifests and training stubs for a **multilingual African sign language encoder** (images, word-level video, sentence-level video, landmarks, RGB + pose late fusion).

Media files are **not** required in git: JSON catalogs point to Kaggle, Hugging Face, and Figshare paths. Download into `data/raw/` only when training locally.

## Quick links

| Document | Contents |
|----------|----------|
| [**docs/UNIFIED_DATA_PIPELINE.md**](docs/UNIFIED_DATA_PIPELINE.md) | **Main reference** — all pipelines and JSON outputs |
| [docs/WORD_VIDEO_PIPELINE_WRITEUP.md](docs/WORD_VIDEO_PIPELINE_WRITEUP.md) | CASL, KSL, GhSL, SASL word videos |
| [docs/SENTENCE_VIDEO_PIPELINE_WRITEUP.md](docs/SENTENCE_VIDEO_PIPELINE_WRITEUP.md) | SignTalk Ghana sentence video |
| [docs/LANDMARK_PIPELINE_WRITEUP.md](docs/LANDMARK_PIPELINE_WRITEUP.md) | OpenPose + KSL hand landmarks, late fusion |
| [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md) | Push to GitHub (Git LFS) |
| [COLAB_PSC_RUNBOOK.md](COLAB_PSC_RUNBOOK.md) | Colab / PSC download notes |

## Primary outputs (`data/manifests/`)

| Manifest | Samples | Description |
|----------|---------|-------------|
| `unified_images.json` | 13,743 | KSLC + Nigerian HF static images |
| `unified_word_videos.json` | 9,596 | 4 word-level video datasets |
| `unified_sentence_videos.json` | 9,878 | SignTalk Ghana healthcare sentences |
| `unified_landmarks.json` | 134,643 | GhSL OpenPose + KSL hand `.npy` (Git LFS) |
| `rgb_landmark_pairs.json` | 1,198 clips | GhSL RGB + OpenPose for late fusion |

## Word-level video datasets (4)

| Dataset | Language | Videos |
|---------|----------|--------|
| CASL-W60 | `casl` | 5,889 |
| KSL eKitabu | `ksl` | 2,237 |
| GhSL (James Zokah) | `gse` | 1,198 |
| SASL place names | `sfs` | 272 |

## Repository layout

```text
africansl_encoder/
  configs/          # dataset_registry, languages, per-modality configs
  data/
    manifests/      # unified + remote JSON catalogs
    cache/          # small label files (CSV, PDF, xlsx)
    raw/            # optional local media (_SOURCE.txt only in git)
  docs/             # pipeline writeups
  scripts/          # manifest builders, inventory fetchers
  src/data/         # parsers, ManifestDataset, late fusion loader
```

## Setup

```bash
pip install -r requirements.txt
```

Kaggle inventories need [Kaggle API](https://www.kaggle.com/docs/api) credentials (`~/.kaggle/kaggle.json`).

## Rebuild manifests

```bash
# Images
python scripts/build_unified_image_manifest.py --fetch-kaggle-label-csv --refresh-hf

# Word videos (run fetch_ghsl_kaggle_inventory.py once first)
python scripts/fetch_ghsl_kaggle_inventory.py
python scripts/build_unified_word_video_manifest.py

# Sentence videos
python scripts/build_unified_sentence_video_manifest.py

# Landmarks + RGB/landmark fusion index
python scripts/fetch_ksl_hand_landmarks_inventory.py
python scripts/build_unified_landmark_manifest.py
python scripts/build_rgb_landmark_pair_index.py
```

## Late fusion (RGB + landmarks)

```python
from pathlib import Path
from src.data.late_fusion_dataset import LateFusionClipDataset

ds = LateFusionClipDataset(
    Path("data/manifests/rgb_landmark_pairs_gse.json"),
    Path("data/raw"),
    language_code="gse",
    require_local_files=True,
    num_frames=32,
)
```

See [docs/LANDMARK_PIPELINE_WRITEUP.md](docs/LANDMARK_PIPELINE_WRITEUP.md).

## Design principles

1. **Remote-first** — train from `kaggle_path` / `remote_url` without copying full datasets into the repo.
2. **Separate manifests** per modality (image / word / sentence / landmarks).
3. **`language_code` + `unified_label`** — e.g. `ksl::Agreement`, `gse::sent_1000`; no global gloss index across languages.
4. **Per-language vocabs** (planned under `data/vocabs/`).

## License

Dataset licenses vary by source (Kaggle, HF, Figshare). See `configs/dataset_registry.json` and each dataset’s `source_url`. Code in this repository is provided for research use unless otherwise noted.

## Citation

If you use this pipeline, cite the underlying datasets (KSLC, Lanfrica NSL, CASL-W60, GhSL, SignTalk-GH, SASL place names, etc.) and document which manifest version (`metadata.created_at` in each JSON file) you used.
