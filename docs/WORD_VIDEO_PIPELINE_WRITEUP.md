# Word-Level Video Pipeline — Writeup

**Project:** Multilingual African Sign Language Encoder  
**Repository:** `africansl_encoder/`  
**Canonical manifest:** `data/manifests/unified_word_videos.json`  
**Last updated:** 2026-06-01  

This document mirrors the image pipeline writeup (`docs/DATA_PIPELINE_WRITEUP.md` §6–8) for **isolated word-level sign videos** only. Media is **not** downloaded; training uses Kaggle API paths or Figshare `ndownloader` URLs.

---

## 1. Goal

One JSON catalog for **word-level video** across African sign languages (plus separate tracks for landmarks/sensor):

- Every row is one **video file** (`.mp4`, `.mov`).
- Each row has **`language_code`**, **`language_id`**, **`unified_label`**, **`split`** (when known), and **`storage_backend`**.
- **No mixing** of languages in a batch unless you explicitly build multilingual training — filter on `language_code` and `source_dataset`.

**Not in this file:** static images (`unified_images.json`), OpenPose/MediaPipe landmarks (`unified_landmarks.json`), sentence video (`unified_sentence_videos.json` — see `docs/SENTENCE_VIDEO_PIPELINE_WRITEUP.md`).

---

## 2. Architecture

```mermaid
flowchart TB
  subgraph config [Configuration]
    DR["configs/dataset_registry.json"]
    WV["configs/word_video_datasets.json"]
    LG["configs/languages.json"]
  end

  subgraph sources [Remote sources]
    RWV["remote_word_videos.json"]
    GHI["inventory_ghsl_kaggle.json"]
    CACHE["data/cache/ — PDF, xlsx, CSV labels"]
  end

  subgraph build [Build]
    BWV["scripts/build_unified_word_video_manifest.py"]
    FGH["scripts/fetch_ghsl_kaggle_inventory.py"]
    UI["data/manifests/unified_word_videos.json"]
  end

  DR --> BWV
  WV --> BWV
  LG --> BWV
  RWV --> BWV
  GHI --> BWV
  CACHE --> BWV
  FGH --> GHI
  BWV --> UI
```

---

## 3. Configuration

### 3.1 `configs/word_video_datasets.json`

Enabled word-video sources only:

| dataset_id | language_code | Kaggle / Figshare |
|------------|---------------|-------------------|
| `casl_w60` | `casl` | `mwakalucky/casl-w60` |
| `ksl_videos` | `ksl` | `ekitabu/kenyan-sign-language-videos` |
| `ghsl_word_videos` | `gse` | `jameszokah/ghsl-dataset` |
| `sasl_place_names` | `sfs` | UFS Figshare article `29376494` |

### 3.2 `configs/languages.json` (video rows)

| language_code | language_id | Used by word videos |
|---------------|-------------|---------------------|
| ksl | 0 | ksl_videos |
| casl | 1 | casl_w60 |
| gse | 2 | ghsl_word_videos |
| sfs | 3 | sasl_place_names |

---

## 4. Primary deliverable — `unified_word_videos.json`

**Path:** `data/manifests/unified_word_videos.json` (~11 MB)

### 4.1 Metadata (2026-06-01 build)

| Field | Value |
|-------|--------|
| `num_samples` | **9,596** |
| `num_labeled_gloss` | **9,596** |
| `num_with_kaggle_path` | 9,324 |
| `num_with_direct_url` | 272 (SASL Figshare) |

**By language:**

| language_code | Samples |
|---------------|---------|
| casl | 5,889 |
| ksl | 2,237 |
| gse | 1,198 |
| sfs | 272 |

**By dataset:**

| source_dataset | Samples |
|----------------|---------|
| casl_w60 | 5,889 |
| ksl_videos | 2,237 |
| ghsl_word_videos | 1,198 |
| sasl_place_names | 272 |

**Per-dataset stats** (in manifest `metadata.per_dataset_stats`):

| Dataset | Videos | Splits | Label source |
|---------|--------|--------|--------------|
| casl_w60 | 5,889 | train 3,667 · val 679 · test 1,543 | `CASL SIGNS WORDS.pdf` (G001–G060) |
| ksl_videos | 2,237 | train 1,487 · val 300 · test 450 | `splits_info.csv` |
| ghsl_word_videos | 1,198 | (from path when present) | Gloss folder name |
| sasl_place_names | 272 | — | Filename + Figshare xlsx metadata |

### 4.2 Count reconciliation (vs Kaggle/Figshare)

| Source | In manifest | On host | Note |
|--------|-------------|---------|------|
| CASL-W60 | 5,889 | 5,889 mp4 + 2 pdf | All videos included |
| KSL eKitabu | 2,237 | 2,237 mov | `ekitabu/ksl-video-dataset` is a **duplicate** slug — do not add twice |
| GhSL | 1,198 | 1,198 mp4 | ~134k **files** on Kaggle include OpenPose JSON → `unified_landmarks.json` |
| SASL | 272 | 280 mp4 on Figshare | **8 duplicate filenames** deduped (two Figshare IDs per name) |

**Optional:** include all 280 SASL rows (+8) if you want every Figshare file ID.

### 4.3 Supporting inventory files

| File | Role |
|------|------|
| `data/manifests/remote_word_videos.json` | CASL + KSL + SASL listing (8,406 rows; no GhSL) |
| `data/manifests/inventory_ghsl_kaggle.json` | Full GhSL Kaggle list (1,198 mp4 + 133k json) |
| `data/cache/casl_w60/CASL_SIGNS_WORDS.pdf` | CASL gloss table |
| `data/cache/sasl_place_names/SASL_Place-Name_Signs.xlsx` | SASL geography / verification |
| `data/cache/ksl_videos/splits_info.csv` | KSL official splits |

---

## 5. Datasets (final word-video set)

### 5.1 CASL-W60 — Central African Sign Language

| Field | Value |
|-------|--------|
| **Link** | https://www.kaggle.com/datasets/mwakalucky/casl-w60 |
| **Kaggle slug** | `mwakalucky/casl-w60` |
| **language_code** | `casl` · **language_id** `1` |
| **License** | C-UDA |
| **Videos** | 5,889 |
| **Glosses** | 60 (from PDF: G001–G060) |
| **Layout** | `CASL/train|test/G001S01T01.mp4` |
| **Signers** | Parsed from filename (`signer_001`, …) |
| **Parser** | `src/data/parsers/casl.py`, `casl_gloss.py` |

### 5.2 KSL videos — eKitabu

| Field | Value |
|-------|--------|
| **Link** | https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos |
| **Kaggle slug** | `ekitabu/kenyan-sign-language-videos` |
| **language_code** | `ksl` · **language_id** `0` |
| **License** | CC0-1.0 |
| **Videos** | 2,237 |
| **Classes** | 30 gloss folders |
| **Layout** | `Agreement/Signer_01_1.mov` |
| **Splits** | `splits_info.csv` (1,487 / 300 / 450) |
| **Parser** | `src/data/parsers/ksl_videos.py`, `ksl_splits.py` |

**Same corpus as:** `ekitabu/ksl-video-dataset` (mirror upload).

**Not the same as:** `kslc_images` (photos), `ksl_hand_landmarks` (MediaPipe `.npy` in `unified_landmarks.json`).

### 5.3 GhSL word videos — James Zokah

| Field | Value |
|-------|--------|
| **Link** | https://www.kaggle.com/datasets/jameszokah/ghsl-dataset |
| **Kaggle slug** | `jameszokah/ghsl-dataset` |
| **language_code** | `gse` · **language_id** `2` |
| **License** | MIT |
| **Videos** | 1,198 (one primary `.mp4` per gloss folder) |
| **Layout** | `GSL_openpose_data/TOOTH_BRUSH/TOOTH_BRUSH.mp4` |
| **Glosses** | ~1,198 folder names (e.g. `TOOTH_BRUSH` → `TOOTH BRUSH`) |
| **Parser** | `src/data/parsers/ghsl_openpose.py` (`parse_ghsl_video_sample`) |

**OpenPose JSON** (133,007 frames) → `unified_landmarks.json` (`ghsl_openpose_keypoints`), not this file.

### 5.4 SASL place-name signs — UFS Figshare

| Field | Value |
|-------|--------|
| **Link** | https://ufs.figshare.com/articles/dataset/SASL_Place-Name_Signs_Research_Data_Collection/29376494 |
| **DOI** | https://doi.org/10.38140/ufs.29376494 |
| **language_code** | `sfs` · **language_id** `3` |
| **License** | CC BY-NC-SA 4.0 |
| **Videos** | 272 unique (280 on Figshare with 8 duplicate names) |
| **Layout** | `Fulton 01.mp4`, `Bloemfontein 07.mp4`, … |
| **Task** | `place_name_recognition` (not generic `isolated_word_recognition`) |
| **Storage** | `storage_backend: figshare`, `remote_url` per file |
| **Parser** | `src/data/parsers/sasl_place_names.py`, `sasl_place_metadata.py` |

Authors note this is **not** an official terminology list.

---

## 6. Unified sample schema

Each element in `samples[]`:

```json
{
  "sample_id": "vid_ksl_videos_ksl_agreement_signer_01_1_mov__9930509f65",
  "storage_backend": "kaggle",
  "kaggle_dataset": "ekitabu/kenyan-sign-language-videos",
  "kaggle_path": "Agreement/Signer_01_1.mov",
  "remote_url": null,
  "file_name": "Agreement/Signer_01_1.mov",
  "file_size_bytes": 5067147,
  "language": "Kenyan Sign Language",
  "language_code": "ksl",
  "language_id": 0,
  "country": "Kenya",
  "modality": "video",
  "level": "word",
  "task": "isolated_word_recognition",
  "label": "Agreement",
  "label_type": "gloss",
  "unified_label": "ksl::Agreement",
  "source_dataset": "ksl_videos",
  "source_url": "https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos",
  "domain": "general",
  "license": "CC0-1.0",
  "signer_id": "signer_01",
  "split": "train",
  "metadata": {
    "downloaded": false,
    "repetition": 1,
    "split_from_csv": true
  }
}
```

**SASL example** uses `task: "place_name_recognition"`, `storage_backend: "figshare"`, and `remote_url: "https://ndownloader.figshare.com/files/..."`.

### Design rules

- **`unified_label`** — always `language_code::gloss` (e.g. `casl::call`, `sfs::Bloemfontein`).
- **`language_id`** — model conditioning index from `configs/languages.json`.
- **`sign_class_id`** — from per-language vocab at train time (`data/vocabs/{code}_gloss_vocab.json`).
- **`metadata.downloaded`** — always `false` until you implement streaming loaders.

---

## 7. Scripts — step-by-step

### Step 1 — GhSL inventory (once; ~15–25 min)

```bash
python scripts/fetch_ghsl_kaggle_inventory.py
```

Writes `data/manifests/inventory_ghsl_kaggle.json` (videos + keypoint paths).

### Step 2 — Build unified word videos (main command)

```bash
python scripts/build_unified_word_video_manifest.py
```

Defaults:

- Input: `data/manifests/remote_word_videos.json`
- GhSL: `data/manifests/inventory_ghsl_kaggle.json`
- Output: `data/manifests/unified_word_videos.json`

Label sidecars are loaded automatically from `data/cache/` when present:

| Cache path | Dataset |
|------------|---------|
| `data/cache/casl_w60/CASL_SIGNS_WORDS.pdf` | CASL |
| `data/cache/sasl_place_names/SASL_Place-Name_Signs.xlsx` | SASL |
| `data/cache/ksl_videos/splits_info.csv` | KSL |

### Step 3 — Force refresh label sidecars

```bash
python scripts/build_unified_word_video_manifest.py \
  --fetch-casl-gloss-pdf \
  --fetch-sasl-place-xlsx \
  --fetch-ksl-splits-csv
```

### Step 4 — Landmarks (separate manifest, same GhSL Kaggle zip)

```bash
python scripts/build_unified_landmark_manifest.py
```

Output: `data/manifests/unified_landmarks.json` (GhSL OpenPose + KSL hand `.npy`).

### Step 5 — Vocab and splits (planned)

```bash
python scripts/build_gloss_vocabs.py \
  --manifest data/manifests/unified_word_videos.json \
  --out-dir data/vocabs

# Planned: data/splits/word_videos_v1.json
```

---

## 8. Parsers

| dataset_id | Module | What it sets |
|------------|--------|--------------|
| `casl_w60` | `casl.py`, `casl_gloss.py` | Gloss from PDF; signer, session, trial |
| `ksl_videos` | `ksl_videos.py`, `ksl_splits.py` | Gloss from folder; split from CSV |
| `ghsl_word_videos` | `ghsl_openpose.py` | Gloss from `GSL_openpose_data/{GLOSS}/` |
| `sasl_place_names` | `sasl_place_names.py`, `sasl_place_metadata.py` | Place gloss + xlsx fields |

Registry: `src/data/parsers/__init__.py` → `PARSERS`.

---

## 9. Keeping languages separate

```mermaid
flowchart LR
  subgraph batch [One batch — pick ONE]
    V1[CASL video]
    V2[KSL video]
    V3[GhSL video]
    V4[SASL video]
  end
  subgraph meta [Never merge labels]
    L1["casl::call"]
    L2["ksl::Agreement"]
    L3["gse::TOOTH BRUSH"]
    L4["sfs::Bloemfontein"]
  end
  V1 --> L1
  V2 --> L2
  V3 --> L3
  V4 --> L4
```

- Filter training: `language_code == "ksl"` **and** `source_dataset == "ksl_videos"`.
- GhSL **video** and **landmarks** share `gse` but use different manifests and `source_dataset` values.
- Do not combine with `unified_images.json` in the same batch without explicit multi-task design.

---

## 10. Explicitly NOT in word-video manifest

| Link / resource | Why excluded |
|-----------------|--------------|
| Task Mate / KSLC | **Images** → `unified_images.json` |
| KSL hand landmarks | **Landmarks** → `unified_landmarks.json` |
| SignTalk Ghana | **Sentence** level → `unified_sentence_videos.json` |
| GSL UoM JPEG frames | **Sentence frames** → separate track |
| Nigerian HF | **Images** |
| ASL dataglove Figshare | **Sensor** → `unified_sensor_timeseries.json` |
| AfriSign / Sign-Bibles | **Sentence** |
| RWTH-PHOENIX | German DGS **sentence**; non-African baseline only |
| YouTube playlists | Not cataloged (licensing / no isolated gloss manifest) |

---

## 11. Quick reference — links

| Dataset | URL |
|---------|-----|
| CASL-W60 | https://www.kaggle.com/datasets/mwakalucky/casl-w60 |
| KSL videos | https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos |
| GhSL | https://www.kaggle.com/datasets/jameszokah/ghsl-dataset |
| SASL place names | https://ufs.figshare.com/articles/dataset/SASL_Place-Name_Signs_Research_Data_Collection/29376494 |

---

*See also: `docs/DATA_PIPELINE_WRITEUP.md` (images + global pipeline), `README.md`, `COLAB_PSC_RUNBOOK.md`.*
