# AfriSignEncoder — Data Pipeline Writeup

**Project:** Multilingual African Sign Language Encoder (research footprint)  
**Working name:** AfriSignEncoder  
**Repository:** `africansl_encoder/`  
**Last updated:** 2026-06-02  

This document records what was built, why, every major step, file names, dataset links, and how the pieces connect. Media files are **not** stored in the repo; we use **remote-first manifests** (Kaggle + Hugging Face pointers).

**Start here for a single overview (image + word + sentence):** [UNIFIED_DATA_PIPELINE.md](UNIFIED_DATA_PIPELINE.md)

---

## 1. Project goal

Build a **reproducible data layer** for a shared multimodal encoder across low-resource African sign languages:

- One **JSON catalog** per modality (images, word videos, sentence videos).
- Every sample carries **language**, **task**, **level**, and **storage backend** (Kaggle / Hugging Face).
- Training can stream files from Kaggle/HF without copying full datasets into `data/raw/`.

The encoder and training loop are **planned**; this repo currently delivers **inventory + unified manifests + parsers + preprocessing stubs**.

---

## 2. Architecture overview

```mermaid
flowchart TB
  subgraph config [Configuration JSON]
    DR["configs/dataset_registry.json"]
    LD["configs/languages.json"]
    ID["configs/image_datasets.json"]
  end

  subgraph phase1 [Phase 1 — Remote inventory]
    CRI["scripts/collect_remote_inventory.py"]
    MRI["scripts/merge_remote_inventories.py"]
    RIM["data/manifests/remote_inventory_merged.json"]
    CRI --> RIM
    MRI --> RIM
  end

  subgraph phase2 [Phase 2 — Task manifests]
    BRM["scripts/build_remote_manifests.py"]
    RWV["data/manifests/remote_word_videos.json"]
    RSV["data/manifests/remote_sentence_videos.json"]
    RLM["data/manifests/remote_landmarks.json"]
    RAS["data/manifests/remote_all_samples.json"]
    RIM --> BRM
    BRM --> RWV
    BRM --> RSV
    BRM --> RLM
    BRM --> RAS
  end

  subgraph phase3a [Phase 3a — Unified images]
    BUI["scripts/build_unified_image_manifest.py"]
    UI["data/manifests/unified_images.json"]
    DR --> BUI
    ID --> BUI
    LD --> BUI
    RIM --> BUI
    BUI --> UI
  end

  subgraph phase3b [Phase 3b — Unified word videos]
    FGH["scripts/fetch_ghsl_kaggle_inventory.py"]
    BWV["scripts/build_unified_word_video_manifest.py"]
    UWV["data/manifests/unified_word_videos.json"]
    WV["configs/word_video_datasets.json"]
    RWV --> BWV
    FGH --> BWV
    WV --> BWV
    DR --> BWV
    LD --> BWV
    BWV --> UWV
  end

  subgraph phase3c [Phase 3c — Unified sentence videos]
    BSV["scripts/build_unified_sentence_video_manifest.py"]
    USV["data/manifests/unified_sentence_videos.json"]
    SV["configs/sentence_video_datasets.json"]
    RSV --> BSV
    SV --> BSV
    DR --> BSV
    LD --> BSV
    BSV --> USV
  end

  subgraph phase4 [Phase 4 — Enrichment and training prep]
    EM["scripts/enrich_manifests.py"]
    BGV["scripts/build_gloss_vocabs.py"]
    VOC["data/vocabs/*_gloss_vocab.json"]
    PARS["src/data/parsers/*.py"]
    DS["src/data/dataset.py"]
    UI --> EM
    EM --> BGV
    BGV --> VOC
    PARS --> EM
    VOC --> DS
    UI --> DS
  end
```

---

## 3. Directory layout

```text
africansl_encoder/
  configs/
    dataset_registry.json      # All 13 datasets (video, image, landmark, HF, Kaggle)
    languages.json             # language_code → language_id for model conditioning
    image_datasets.json        # Image-only sources, exclusions, label formats
    word_video_datasets.json   # Word-level video sources (unified_word_videos.json)
    sentence_video_datasets.json  # Sentence-level video (unified_sentence_videos.json)
    landmark_datasets.json     # OpenPose / MediaPipe landmark sources
    sensor_datasets.json       # Dataglove sensor sources (e.g. ASL auxiliary)
  data/
    raw/                       # Placeholders only (_SOURCE.txt); no media downloaded
    manifests/                 # JSON catalogs (see section 5)
    vocabs/                    # (generated) per-language gloss vocabularies
    splits/                    # (planned) frozen train/val/test
  docs/
    DATA_PIPELINE_WRITEUP.md       # This file (overview + images)
    WORD_VIDEO_PIPELINE_WRITEUP.md # Word-level video catalog (full detail)
  scripts/                     # CLI builders and utilities
  src/data/                    # Parsers, HF helpers, dataset, collate, preprocess
  README.md
  COLAB_PSC_RUNBOOK.md
  requirements.txt
```

---

## 4. Configuration files

### 4.1 `configs/dataset_registry.json`

Master list of **13 datasets**: CASL, KSL videos/images/landmarks, Ghana (SignTalk, GhSL, GSL images, Zenodo lexicon), SASL, Nigerian HF, AfriSign, Sign-Bibles.

Each entry includes: `dataset_id`, `language`, `language_code`, `raw_subdir`, `source_url`, `expected_levels`, `expected_modalities`, `domain`, `license`.

### 4.2 `configs/languages.json`

Maps sign languages to integer **`language_id`** for the model (separate from per-language **gloss class id**):

| language_code | language_id | Name |
|---------------|-------------|------|
| ksl | 0 | Kenyan Sign Language |
| casl | 1 | Central African Sign Language |
| gse | 2 | Ghanaian Sign Language |
| sfs | 3 | South African Sign Language |
| nsi | 4 | Nigerian Sign Language |
| multi | 5 | Multiple |

### 4.3 `configs/image_datasets.json`

Controls **unified image** build:

- Which image datasets are **enabled**.
- **Excluded:** `task_mate_ksl_images` (duplicate of KSLC).
- Per-dataset: Kaggle slug, HF repo, label format notes.

### 4.4 `configs/word_video_datasets.json`

Controls **`unified_word_videos.json`**: CASL, KSL videos, GhSL word mp4, SASL place-names. See **`docs/WORD_VIDEO_PIPELINE_WRITEUP.md`** for full detail.

### 4.5 `configs/sentence_video_datasets.json`

Controls **`unified_sentence_videos.json`**: SignTalk Ghana sentence videos. See **`docs/SENTENCE_VIDEO_PIPELINE_WRITEUP.md`** for full detail.

---

## 5. Manifest JSON files (names and roles)

### 5.1 Primary deliverables

| File | Path | Description |
|------|------|-------------|
| **Unified images** | `data/manifests/unified_images.json` | Static images — KSL + NSI, ~13.7k rows |
| **Unified word videos** | `data/manifests/unified_word_videos.json` | Word-level videos — **9,596** rows (4 datasets) |
| **Unified landmarks** | `data/manifests/unified_landmarks.json` | GhSL OpenPose + KSL hand `.npy` — **134,643** rows |
| **Unified sensor** | `data/manifests/unified_sensor_timeseries.json` | ASL dataglove (non-African auxiliary) — 1,000 rows |
| **Unified sentence videos** | `data/manifests/unified_sentence_videos.json` | SignTalk Ghana — **9,878** rows |

**`unified_images.json` metadata (2026-06-01):**

- `num_samples`: 13,743  
- `by_language`: ksl 8,928 · nsi 4,929 (4,815 listed in one build; train+test = 4,929 with `--refresh-hf`)  
- `num_labeled_gloss`: 6,249 (KSLC `Train.csv` only until `--fetch-hf-labels`)  
- `by_dataset`: `kslc_images`, `nigerian_sign_to_speech`  

**`unified_word_videos.json` metadata (2026-06-01):**

- `num_samples`: **9,596**  
- `by_language`: casl 5,889 · ksl 2,237 · gse 1,198 · sfs 272  
- `num_labeled_gloss`: **9,596** (CASL PDF + KSL CSV + folder names + SASL xlsx)  
- `num_with_kaggle_path`: 9,324 · `num_with_direct_url`: 272 (SASL Figshare)  
- `by_dataset`: `casl_w60`, `ksl_videos`, `ghsl_word_videos`, `sasl_place_names`  
- Full writeup: **`docs/WORD_VIDEO_PIPELINE_WRITEUP.md`**  

**`unified_sentence_videos.json` metadata (2026-06-02):**

- `num_samples`: **9,878**  
- `by_language`: gse 9,878  
- `num_labeled_translation`: **9,878** (English sentence text from `Metadata.xlsx`)  
- `num_unique_sentence_ids`: 4,026  
- `by_dataset`: `signtalk_ghana`  
- Full writeup: **`docs/SENTENCE_VIDEO_PIPELINE_WRITEUP.md`**  

### 5.2 Remote inventory (source for builders)

| File | Path | Size (approx.) | Role |
|------|------|----------------|------|
| Merged inventory | `data/manifests/remote_inventory_merged.json` | ~24 MB | File lists from Kaggle/HF/GitHub/Zenodo APIs; input to unified image builder |

### 5.3 Remote task manifests (video / landmark — next phase)

| File | Path | Size (approx.) | Role |
|------|------|----------------|------|
| Word videos | `data/manifests/remote_word_videos.json` | ~6 MB | CASL, KSL, SASL word-level video refs |
| Sentence videos | `data/manifests/remote_sentence_videos.json` | ~8 MB | SignTalk listing (input to unified builder) |
| Landmarks | `data/manifests/remote_landmarks.json` | ~1 MB | Pose/landmark files |
| All remote samples | `data/manifests/remote_all_samples.json` | ~29 MB | Combined remote catalog |

### 5.4 Removed as redundant (cleanup)

Deleted to reduce duplication (regenerate with `build_global_manifests.py` only if you use local `data/raw/` copies):

- Empty scaffold manifests: `images.json`, `word_videos.json`, `sentence_videos.json`, `landmarks.json`, `all_samples.json`, `missing_datasets.json`
- `remote_inventory.json` (duplicate of merged)
- `remote_images.json` (superseded by `unified_images.json`)
- Per-dataset `inventory_*.json` and `kaggle_casl_inventory.json` (merged into `remote_inventory_merged.json`)

**Keep** `remote_word_videos.json`, `remote_sentence_videos.json`, `remote_landmarks.json`, `remote_all_samples.json` as builder inputs.

---

## 6. Image datasets (final set)

### 6.1 Dataset 1 — KSLC (Kenyan Sign Language)

| Field | Value |
|-------|--------|
| **Name** | KSLC: Kenyan Sign Language Classification Dataset |
| **Link** | https://www.kaggle.com/datasets/yonaschanie/kslc-dataset |
| **Kaggle slug** | `yonaschanie/kslc-dataset` |
| **language_code** | `ksl` · **language_id** `0` |
| **Type** | Isolated sign **photos** |
| **Labels** | `Train.csv` — long format: `img_IDS`, `Label` |
| **Glosses** | Church, Friend, Love, Me, Mosque, Seat, Temple, You, Enough/Satisfied, … |
| **Storage** | `storage_backend: "kaggle"`, `kaggle_path`, `kaggle_dataset` |
| **Parser** | `src/data/parsers/kslc.py` |

### 6.2 Dataset 2 — Nigerian Sign Language (Lanfrica / Hugging Face)

| Field | Value |
|-------|--------|
| **Name** | Sign-to-Speech for Nigerian Sign Language |
| **Link** | https://huggingface.co/datasets/Lanfrica/sign-to-speech-for-sign-language-understanding-a-case-study-of-nigerian-sign-language |
| **HF repo** | `Lanfrica/sign-to-speech-for-sign-language-understanding-a-case-study-of-nigerian-sign-language` |
| **language_code** | `nsi` · **language_id** `4` |
| **License** | CC BY-NC 4.0 (gated) |
| **Type** | Static images in `train/`, `test/` |
| **Labels** | Paired `.xml` (PASCAL VOC), `label_map.pbtxt`, `dataset_YOLO/` |
| **Storage** | `storage_backend: "huggingface"`, `remote_url` |
| **Parser** | `src/data/parsers/nigerian_hf.py` |
| **HF listing** | `src/data/hf_images.py` with `--refresh-hf` |

### 6.3 Dataset 3 — GSL_Dataset (Ghanaian — separate track)

| Field | Value |
|-------|--------|
| **Link** | https://www.kaggle.com/datasets/uom190544e/gsl-dataset |
| **language_code** | `gse` · **language_id** `2` |
| **Type** | **Sentence frame sequences** (~111 JPEGs per `sentences*` folder, ~1M files total) |
| **Not in** `unified_images.json` yet | Different `level` (`sentence`), inventory blocked by Kaggle 429 |
| **Parser** | `src/data/parsers/gsl_frames.py` |
| **Planned manifest** | `unified_sentence_frames.json` (clip-level rows, not 1M frames) |

### 6.4 Excluded — Task Mate KSL

| Link | https://www.kaggle.com/datasets/ahmedmesslmani01/task-mate-kenyan-sign-language-classification |
| **Reason** | ~8,928 duplicate `ImageID_*` of KSLC; Kaggle upload often lacks `Train.csv` |

---

## 7. Unified sample schema (`unified_images.json`)

Each element in `samples[]`:

```json
{
  "sample_id": "img_kslc_images_ksl_...",
  "storage_backend": "kaggle | huggingface",
  "kaggle_dataset": "yonaschanie/kslc-dataset",
  "kaggle_path": "Images/Images/ImageID_00A5MDP9.jpg",
  "remote_url": "https://huggingface.co/datasets/.../resolve/main/train/A_....jpg",
  "file_name": "...",
  "language": "Kenyan Sign Language",
  "language_code": "ksl",
  "language_id": 0,
  "modality": "image",
  "level": "image",
  "task": "static_sign_recognition | self_supervised_pretraining",
  "label": "Church",
  "label_type": "gloss | none",
  "unified_label": "ksl::Church",
  "source_dataset": "kslc_images",
  "source_url": "https://...",
  "split": "train | test | null",
  "hf_repo_id": "...",
  "metadata": { "downloaded": false, "label_from_sidecar": true }
}
```

**Design rules:**

- **`language_id`** — model conditioning (KSL vs NSI vs GSE).
- **`unified_label`** — `language_code::gloss` so English gloss strings never collide across languages.
- **`sign_class_id`** — assigned at training time from `data/vocabs/{code}_gloss_vocab.json` (per-language vocab).
- **No download** — `metadata.downloaded: false`; loaders fetch at train time.

---

## 8. Scripts — step-by-step workflow

### Step 0 — Create raw folder placeholders

```bash
python scripts/make_raw_dirs.py \
  --registry configs/dataset_registry.json \
  --raw-root data/raw
```

Creates `data/raw/<group>/<dataset>/_SOURCE.txt` with `source_url`.

### Step 1 — Remote inventory (metadata only)

```bash
python scripts/collect_remote_inventory.py \
  --registry configs/dataset_registry.json \
  --out data/manifests/remote_inventory.json
```

Uses Zenodo, Figshare, HF, GitHub, Kaggle APIs. **Does not download media.**

Merge partial inventories:

```bash
python scripts/merge_remote_inventories.py \
  --out data/manifests/remote_inventory_merged.json \
  data/manifests/inventory_*.json
```

### Step 2 — Remote task manifests (video / image lists)

```bash
python scripts/build_remote_manifests.py \
  --inventory data/manifests/remote_inventory_merged.json \
  --out-dir data/manifests
```

Outputs: `remote_images.json`, `remote_word_videos.json`, `remote_sentence_videos.json`, `remote_landmarks.json`, `remote_all_samples.json`.

### Step 3a — Unified word-level video manifest

First fetch GhSL file list (once):

```bash
python scripts/fetch_ghsl_kaggle_inventory.py
```

Build canonical manifest (uses cached label PDF/xlsx/CSV automatically):

```bash
python scripts/build_unified_word_video_manifest.py
```

Config: `configs/word_video_datasets.json`  
Output: `data/manifests/unified_word_videos.json`  
**Documentation:** `docs/WORD_VIDEO_PIPELINE_WRITEUP.md`

### Step 3b — Unified sentence-level video manifest

```bash
python scripts/build_unified_sentence_video_manifest.py
```

Config: `configs/sentence_video_datasets.json`  
Output: `data/manifests/unified_sentence_videos.json`  
**Documentation:** `docs/SENTENCE_VIDEO_PIPELINE_WRITEUP.md`

| Dataset | Link | Videos in manifest | Labels |
|---------|------|-------------------|--------|
| SignTalk Ghana | https://www.kaggle.com/datasets/responsibleailab/signtalk-ghana | 9,878 | `Metadata.xlsx` (English sentence + category) |

### Word-video datasets (Step 3a)

| Dataset | Link | Videos in manifest | Labels |
|---------|------|-------------------|--------|
| CASL-W60 | https://www.kaggle.com/datasets/mwakalucky/casl-w60 | 5,889 | `CASL SIGNS WORDS.pdf` |
| KSL videos | https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos | 2,237 | `splits_info.csv` + folder |
| GhSL word videos | https://www.kaggle.com/datasets/jameszokah/ghsl-dataset | 1,198 | Gloss folder name |
| SASL place names | https://ufs.figshare.com/articles/dataset/SASL_Place-Name_Signs_Research_Data_Collection/29376494 | 272 | Filename + xlsx |

### Step 4 — Unified image manifest

```bash
python scripts/build_unified_image_manifest.py \
  --fetch-kaggle-label-csv \
  --refresh-hf
```

Optional Nigerian glosses:

```bash
huggingface-cli login
python scripts/build_unified_image_manifest.py \
  --fetch-kaggle-label-csv \
  --refresh-hf \
  --fetch-hf-labels
```

| Flag | Effect |
|------|--------|
| `--fetch-kaggle-label-csv` | Downloads only `Train.csv` for KSLC (not images) |
| `--refresh-hf` | Lists NSL images via `huggingface_hub` (train/ + test/) |
| `--fetch-hf-labels` | Downloads XML / `label_map.pbtxt` for NSL glosses |

### Step 5 — Enrich and vocab (after local download or for path fixes)

```bash
python scripts/enrich_manifests.py \
  --manifest data/manifests/unified_images.json \
  --raw-root data/raw \
  --out data/manifests/unified_images.enriched.json

python scripts/build_gloss_vocabs.py \
  --manifest data/manifests/unified_images.json \
  --out-dir data/vocabs
```

### Step 6 — Summarize any manifest directory

```bash
python scripts/summarize_manifests.py --manifest-dir data/manifests
```

### Step 7 — Local manifests (only when `data/raw/` has files)

```bash
python scripts/build_global_manifests.py \
  --registry configs/dataset_registry.json \
  --raw-root data/raw \
  --out-dir data/manifests
```

### Step 8 — Research blueprint DOCX (optional)

```bash
python scripts/create_research_blueprint_docx.py
```

Reads manifest stats from `data/manifests/` → `outputs/Multilingual_African_Sign_Language_Encoder_Research_Footprint_....docx`.

---

## 9. Source code modules

| Module | Path | Role |
|--------|------|------|
| Parsers registry | `src/data/parsers/__init__.py` | Maps `dataset_id` → parser function |
| KSLC labels | `src/data/parsers/kslc.py` | Long/wide `Train.csv` → gloss |
| Task Mate | `src/data/parsers/task_mate.py` | Optional; self-supervised if no CSV |
| Nigerian HF | `src/data/parsers/nigerian_hf.py` | Split from path |
| GSL frames | `src/data/parsers/gsl_frames.py` | Signer, domain, sentence folder from path |
| CASL | `src/data/parsers/casl.py` | Signer ID from `G001S01T01` filenames |
| HF image listing | `src/data/hf_images.py` | `list_repo_tree`, PASCAL VOC, YOLO label helpers |
| Language IDs | `src/data/languages.py` | `LanguageRegistry` |
| Vocab | `src/data/vocab.py` | Per-language gloss vocab |
| Dataset | `src/data/dataset.py` | `ManifestDataset` → tensors + `language_id` |
| Collate | `src/data/collate.py` | Batches with `language_id`, `sign_class_id` |
| Preprocess | `src/data/preprocess/image.py`, `video.py` | 224×224 ImageNet norm; word/sentence frames |

---

## 10. How languages are kept separate in training

```mermaid
flowchart LR
  subgraph batch [One batch — same level]
    I1[Image KSL]
    I2[Image NSI]
  end
  subgraph ids [Metadata]
    L1["language_id = 0"]
    L2["language_id = 4"]
    C1["sign_class_id in ksl vocab"]
    C2["sign_class_id in nsi vocab"]
  end
  I1 --> L1 --> C1
  I2 --> L2 --> C2
  C1 --> E[Shared encoder]
  C2 --> E
  L1 --> E
  L2 --> E
```

- **Never** use one global class index across languages.
- Pass **`language_id`** every forward pass (embedding or language-specific head).
- **GSL frame sequences** use `level: sentence` in a **separate** manifest later — not mixed with KSLC/NSI static batches.

---

## 11. Training stages (from research blueprint)

| Stage | Data | Manifest |
|-------|------|----------|
| 0 | Unlabeled / weak | Optional flags |
| 1 | KSLC + NSI static images | `unified_images.json` |
| 2 | Word videos | `unified_word_videos.json` (9,596 clips) |
| 3 | Sentence videos + GSL frames | `unified_sentence_videos.json` + future `unified_sentence_frames.json` |
| 4 | Joint multi-task | Controlled batch ratios |
| 5 | Multilingual fine-tune | All African targets |

---

## 12. What was done in this development session (chronological)

1. **Reviewed** repo scaffold: `README.md`, `dataset_registry.json`, remote inventory scripts.
2. **Analyzed** remote manifests (~37.8k remote samples; KSL-heavy images).
3. **Designed** manifest-first pipeline with `language_id` + per-language vocabs.
4. **Implemented** `src/data/` (parsers, dataset, collate, preprocess).
5. **Resolved KSLC vs Task Mate** — use KSLC only; long-format `Train.csv` parser.
6. **Built** `scripts/build_unified_image_manifest.py` + `configs/image_datasets.json`.
7. **Produced** `data/manifests/unified_images.json` with Kaggle KSLC labels (6,249 glosses).
8. **Integrated** Nigerian HF via `--refresh-hf` (4,929 train/test images).
9. **Documented** GSL as sentence-frame track; parser `gsl_frames.py`; not merged into static unified file.
10. **Cleaned** redundant manifest JSON files (see section 5.5).
11. **Built** `unified_word_videos.json` — CASL, KSL, GhSL, SASL (9,596 videos).
12. **Built** `unified_landmarks.json` — GhSL OpenPose + KSL hand landmarks.
13. **Added** `docs/WORD_VIDEO_PIPELINE_WRITEUP.md`.
14. **Built** `unified_sentence_videos.json` — SignTalk Ghana (9,878 videos, 4,031 sentence texts).
15. **Added** `docs/SENTENCE_VIDEO_PIPELINE_WRITEUP.md`, `signtalk` parsers, `build_unified_sentence_video_manifest.py`.

---

## 13. Next steps (not yet implemented)

1. `huggingface-cli login` + `--fetch-hf-labels` for NSI glosses.
2. `python scripts/build_gloss_vocabs.py` → `data/vocabs/` (images + word videos).
3. `data/splits/images_v1.json`, `data/splits/word_videos_v1.json`, `data/splits/sentence_videos_v1.json` — frozen splits.
4. Remote streaming loaders (Kaggle/HF/Figshare at train time).
5. `unified_sentence_frames.json` — GSL UoM JPEG sequences (separate from SignTalk video).
6. Encoder training loop.

---

## 14. Dependencies

`requirements.txt`:

- `tqdm`, `pandas`, `pyyaml`, `openpyxl`
- `numpy`, `pillow`, `opencv-python-headless`
- `huggingface_hub`

Also needed at runtime: **Kaggle CLI** + `~/.kaggle/kaggle.json` for KSLC labels/images.

---

## 15. Quick reference — links

| Dataset | URL |
|---------|-----|
| KSLC | https://www.kaggle.com/datasets/yonaschanie/kslc-dataset |
| Nigerian SL (HF) | https://huggingface.co/datasets/Lanfrica/sign-to-speech-for-sign-language-understanding-a-case-study-of-nigerian-sign-language |
| GSL images/frames | https://www.kaggle.com/datasets/uom190544e/gsl-dataset |
| Lanfrica record | https://lanfrica.com/record/sign-to-speech-for-sign-language-understanding-a-case-study-of-nigerian-sign-language |
| CASL-W60 | https://www.kaggle.com/datasets/mwakalucky/casl-w60 |
| KSL videos | https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos |
| GhSL | https://www.kaggle.com/datasets/jameszokah/ghsl-dataset |
| SASL place names | https://ufs.figshare.com/articles/dataset/SASL_Place-Name_Signs_Research_Data_Collection/29376494 |

**Word-level video detail:** `docs/WORD_VIDEO_PIPELINE_WRITEUP.md`  
**Sentence-level video detail:** `docs/SENTENCE_VIDEO_PIPELINE_WRITEUP.md`  
**SignTalk Ghana:** https://www.kaggle.com/datasets/responsibleailab/signtalk-ghana

---

*End of writeup.*
