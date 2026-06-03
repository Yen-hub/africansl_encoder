# AfriSignEncoder — Unified Data Pipeline

**Project:** Multilingual African Sign Language Encoder (research footprint)  
**Working name:** AfriSignEncoder  
**Repository:** `africansl_encoder/`  
**Last updated:** 2026-06-02  

This is the **single reference** for what was built on the **data layer**: remote inventory, **four** modality pipelines (image, word video, sentence video, **landmarks**), **complete JSON manifests**, and **RGB + landmark late-fusion** clip indices. Encoder training is **not** implemented yet; deliverables are manifests, parsers, `LateFusionClipDataset`, and preprocessing.

**Modality-specific detail:**  
[WORD_VIDEO_PIPELINE_WRITEUP.md](WORD_VIDEO_PIPELINE_WRITEUP.md) · [SENTENCE_VIDEO_PIPELINE_WRITEUP.md](SENTENCE_VIDEO_PIPELINE_WRITEUP.md) · [LANDMARK_PIPELINE_WRITEUP.md](LANDMARK_PIPELINE_WRITEUP.md) · [DATA_PIPELINE_WRITEUP.md](DATA_PIPELINE_WRITEUP.md) (sensor, full script list)

---

## 1. What we built (summary)

| Deliverable | Path | Samples | Status |
|-------------|------|---------|--------|
| **Unified images** | `data/manifests/unified_images.json` | 13,743 | Complete catalog |
| **Unified word videos** | `data/manifests/unified_word_videos.json` | 9,596 | Complete catalog |
| **Unified sentence videos** | `data/manifests/unified_sentence_videos.json` | 9,878 | Complete catalog |
| **Unified landmarks** | `data/manifests/unified_landmarks.json` | 134,643 | Complete catalog (frame-level) |
| **RGB + landmark pairs** | `data/manifests/rgb_landmark_pairs.json` | **1,198** clips | Late fusion (GhSL); see §9 |
| Gloss vocabularies | `data/vocabs/{code}_gloss_vocab.json` | — | **Planned** (`build_gloss_vocabs.py`) |

**Related:**

| Deliverable | Path | Samples |
|-------------|------|---------|
| Unified sensor (ASL auxiliary) | `data/manifests/unified_sensor_timeseries.json` | 1,000 |
| Per-language fusion index | `rgb_landmark_pairs_gse.json` | 1,198 |
| Per-language fusion index | `rgb_landmark_pairs_ksl.json` | 0 (disjoint gloss vocab; see §9) |

**Core principles:**

1. **Remote-first** — JSON lists file paths and URLs; **media is not stored** in the repo (`metadata.downloaded: false`).
2. **Separate canonical manifests** — image, word video, sentence video, and landmarks are **different JSON files** (landmarks are per-frame, not per-clip).
3. **Late fusion index** — `rgb_landmark_pairs.json` joins word **video** rows to landmark **frame lists** for RGB + pose training.
4. **Language separation** — every row has `language_code` and `language_id`; labels use scoped `unified_label` (e.g. `ksl::Agreement`, `gse::sent_1000`). Do not mix languages in a batch unless you design multilingual training explicitly.
5. **Per-language gloss classes** — `sign_class_id` comes from per-language vocabs at train time, not one global index.

---

## 2. End-to-end architecture

Data flows in **four phases**. Phases 1–2 are shared; Phase 3 splits into **four parallel builders**; Phase 3d builds the **late-fusion clip index** from word videos + landmarks.

```mermaid
flowchart TB
  subgraph config [Configuration]
    DR["configs/dataset_registry.json"]
    LG["configs/languages.json"]
    ID["configs/image_datasets.json"]
    WV["configs/word_video_datasets.json"]
    SV["configs/sentence_video_datasets.json"]
    LM["configs/landmark_datasets.json"]
  end

  subgraph p1 [Phase 1 — Remote inventory]
    CRI["collect_remote_inventory.py"]
    MRI["merge_remote_inventories.py"]
    RIM["remote_inventory_merged.json"]
    CRI --> RIM
    MRI --> RIM
  end

  subgraph p2 [Phase 2 — Split by task]
    BRM["build_remote_manifests.py"]
    RWV["remote_word_videos.json"]
    RSV["remote_sentence_videos.json"]
    RIM --> BRM
    BRM --> RWV
    BRM --> RSV
  end

  subgraph p3a [Phase 3a — Images]
    BUI["build_unified_image_manifest.py"]
    UI["unified_images.json"]
    RIM --> BUI
    ID --> BUI
    DR --> BUI
    LG --> BUI
    BUI --> UI
  end

  subgraph p3b [Phase 3b — Word videos]
    FGH["fetch_ghsl_kaggle_inventory.py"]
    GHI["inventory_ghsl_kaggle.json"]
    BWV["build_unified_word_video_manifest.py"]
    UWV["unified_word_videos.json"]
    FGH --> GHI
    RWV --> BWV
    GHI --> BWV
    WV --> BWV
    BWV --> UWV
  end

  subgraph p3c [Phase 3c — Sentence videos]
    BSV["build_unified_sentence_video_manifest.py"]
    USV["unified_sentence_videos.json"]
    META["cache/signtalk_ghana/Metadata.xlsx"]
    RSV --> BSV
    META --> BSV
    SV --> BSV
    BSV --> USV
  end

  subgraph p3d [Phase 3d — Landmarks + late fusion]
    KHI["inventory_ksl_hand_landmarks.json"]
    BLM["build_unified_landmark_manifest.py"]
    ULM["unified_landmarks.json"]
    GHI --> BLM
    KHI --> BLM
    LM --> BLM
    BLM --> ULM
    UWV --> BP["build_rgb_landmark_pair_index.py"]
    ULM --> BP
    BP --> RLP["rgb_landmark_pairs.json"]
  end
```

**Important:** `remote_all_samples.json` (~37,781 rows) is a **union catalog** for reference. Training should use the **unified_*.json** files for each task, not `remote_all_samples.json`.

---

## 3. Repository layout (data-related)

```text
africansl_encoder/
  configs/
    dataset_registry.json       # 15 registered datasets (not all unified yet)
    languages.json              # language_code → language_id
    image_datasets.json         # Image pipeline sources
    word_video_datasets.json      # Word-video pipeline sources
    sentence_video_datasets.json  # Sentence-video pipeline sources
    landmark_datasets.json        # Landmarks (separate track)
    sensor_datasets.json          # ASL dataglove (auxiliary)

  data/
    raw/                        # Placeholders + _SOURCE.txt only (no media)
    cache/                        # Small label sidecars (CSV, PDF, xlsx) — not videos
    manifests/                  # All JSON catalogs (see §4)
    vocabs/                     # Planned — per-language gloss JSON

  scripts/                      # build_*_manifest.py, fetch_*_inventory.py
  src/data/                     # parsers/, dataset.py, preprocess/, collate.py
  docs/                         # This file + modality writeups
```

---

## 4. JSON files — intermediate vs complete

All paths: `data/manifests/` unless noted.

### 4.1 Complete manifests (use these for training design)

| File | Level | Rows | Labeled | Datasets inside |
|------|-------|------|---------|-----------------|
| **`unified_images.json`** | image | 13,743 | **6,249** gloss | `kslc_images`, `nigerian_sign_to_speech` |
| **`unified_word_videos.json`** | word | 9,596 | **9,596** gloss | `casl_w60`, `ksl_videos`, `ghsl_word_videos`, `sasl_place_names` |
| **`unified_sentence_videos.json`** | sentence | 9,878 | **9,878** English sentence | `signtalk_ghana` |
| **`unified_landmarks.json`** | word (per frame) | 134,643 | **134,643** gloss | `ghsl_openpose_keypoints`, `ksl_hand_landmarks` |
| **`rgb_landmark_pairs.json`** | word (per clip) | 1,198 | gloss + pose list | GhSL RGB↔OpenPose pairs for late fusion |

### 4.2 Intermediate / builder inputs

| File | Role |
|------|------|
| `remote_inventory_merged.json` | Master file list from Kaggle/HF/APIs → feeds **image** builder + Phase 2 |
| `remote_word_videos.json` | Word-video subset → **word** builder |
| `remote_sentence_videos.json` | Sentence-video subset → **sentence** builder |
| `remote_landmarks.json` | Landmark subset → landmark builder |
| `remote_all_samples.json` | Combined remote rows (reference only) |
| `inventory_ghsl_kaggle.json` | GhSL Kaggle listing (word mp4 + OpenPose json) |
| `inventory_ksl_hand_landmarks.json` | KSL hand `.npy` listing |

### 4.3 Label cache (small downloads, not media)

| Path | Used by |
|------|---------|
| `data/cache/casl_w60/CASL_SIGNS_WORDS.pdf` | Word — CASL glosses |
| `data/cache/ksl_videos/splits_info.csv` | Word — KSL train/val/test |
| `data/cache/sasl_place_names/SASL_Place-Name_Signs.xlsx` | Word — SASL metadata |
| `data/cache/signtalk_ghana/Metadata.xlsx` | Sentence — English text + category |

---

## 5. Configuration

### 5.1 Language IDs (`configs/languages.json`)

| language_code | language_id | Name | Used in unified manifests |
|---------------|-------------|------|---------------------------|
| ksl | 0 | Kenyan Sign Language | images, word videos |
| casl | 1 | Central African Sign Language | word videos |
| gse | 2 | Ghanaian Sign Language | word videos, sentence videos |
| sfs | 3 | South African Sign Language | word videos |
| nsi | 4 | Nigerian Sign Language | images |
| multi | 5 | Multiple African Sign Languages | registry only (AfriSign, Sign-Bibles) |
| asl | 6 | American Sign Language | sensor only (non-African auxiliary) |

### 5.2 Dataset registry

**15 datasets** are registered in `configs/dataset_registry.json`. Only a subset appear in the three unified manifests above.

**Registered but not in image / word / sentence unified files yet:**  
`task_mate_ksl_images` (excluded duplicate of KSLC), `gsl_images` (~1M sentence **frames**), `gsl_lexicon_openpose`, `afrisign`, `sign_bibles`, `ksl_hand_landmarks` and `ghsl_openpose_keypoints` (landmarks track), `asl_dataglove_du` (sensor).

---

## 6. Pipeline A — Images

### 6.1 Flow

```
remote_inventory_merged.json
  + configs/image_datasets.json
  + configs/dataset_registry.json
  + configs/languages.json
  + label sidecars (KSLC Train.csv; optional NSI HF labels)
        │
        ▼
  scripts/build_unified_image_manifest.py
        │
        ▼
  data/manifests/unified_images.json   ← COMPLETE
```

### 6.2 Datasets in the complete JSON

| dataset_id | language_code | Source | Modality | Labels |
|------------|---------------|--------|----------|--------|
| `kslc_images` | ksl | [KSLC Kaggle](https://www.kaggle.com/datasets/yonaschanie/kslc-dataset) | Isolated sign **photos** | `Train.csv` (long format) |
| `nigerian_sign_to_speech` | nsi | [Lanfrica HF](https://huggingface.co/datasets/Lanfrica/sign-to-speech-for-sign-language-understanding-a-case-study-of-nigerian-sign-language) | Static images | XML / `label_map.pbtxt` (optional `--fetch-hf-labels`) |

**Excluded:** `task_mate_ksl_images` — duplicate of KSLC (~8,928 overlapping IDs).

### 6.3 Counts and label coverage

| Metric | Value |
|--------|-------|
| Total samples | 13,743 |
| By language | ksl 8,928 · nsi 4,815 |
| **With gloss label** | **6,249** (mostly KSLC; NSI needs HF label fetch) |
| `level` | `image` |
| `task` | `static_sign_recognition` or `self_supervised_pretraining` |
| `unified_label` | `ksl::Church`, `nsi::…` |

### 6.4 Build command

```bash
python scripts/build_unified_image_manifest.py \
  --fetch-kaggle-label-csv \
  --refresh-hf
```

Optional NSI glosses: `huggingface-cli login` then add `--fetch-hf-labels`.

### 6.5 Parsers

`src/data/parsers/kslc.py`, `nigerian_hf.py`

---

## 7. Pipeline B — Word-level video

### 7.1 Flow

```
remote_word_videos.json          (CASL, KSL, SASL from Phase 2)
  + inventory_ghsl_kaggle.json     (GhSL word mp4 — from fetch script)
  + configs/word_video_datasets.json
  + label sidecars (PDF, CSV, xlsx)
        │
        ▼
  scripts/build_unified_word_video_manifest.py
        │
        ▼
  data/manifests/unified_word_videos.json   ← COMPLETE
```

**SignTalk is explicitly excluded** from this manifest (sentence-level only).

### 7.2 Datasets in the complete JSON

| dataset_id | language_code | Source | Videos | Label source |
|------------|---------------|--------|--------|--------------|
| `casl_w60` | casl | [CASL-W60](https://www.kaggle.com/datasets/mwakalucky/casl-w60) | 5,889 | `CASL SIGNS WORDS.pdf` (G001–G060) |
| `ksl_videos` | ksl | [eKitabu KSL videos](https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos) | 2,237 | Folder gloss + `splits_info.csv` |
| `ghsl_word_videos` | gse | [GhSL Kaggle](https://www.kaggle.com/datasets/jameszokah/ghsl-dataset) | 1,198 | Gloss folder name |
| `sasl_place_names` | sfs | [UFS Figshare](https://ufs.figshare.com/articles/dataset/SASL_Place-Name_Signs_Research_Data_Collection/29376494) | 272 unique | Filename + xlsx (280 on host, 8 dup names deduped) |

### 7.3 Counts

| Metric | Value |
|--------|-------|
| Total samples | 9,596 |
| All gloss-labeled | 9,596 |
| `level` | `word` |
| `task` | `isolated_word_recognition` (SASL: `place_name_recognition`) |
| Storage | Kaggle paths (9,324) + Figshare URLs (272) |

### 7.4 Build commands

```bash
python scripts/fetch_ghsl_kaggle_inventory.py   # once (~15–25 min)
python scripts/build_unified_word_video_manifest.py
```

Optional label refresh:

```bash
python scripts/build_unified_word_video_manifest.py \
  --fetch-casl-gloss-pdf \
  --fetch-sasl-place-xlsx \
  --fetch-ksl-splits-csv
```

### 7.5 Parsers

`casl.py`, `casl_gloss.py`, `ksl_videos.py`, `ksl_splits.py`, `ghsl_openpose.py` (video), `sasl_place_names.py`, `sasl_place_metadata.py`

---

## 8. Pipeline C — Sentence-level video

### 8.1 Flow

```
remote_sentence_videos.json
  + data/cache/signtalk_ghana/Metadata.xlsx
  + configs/sentence_video_datasets.json
        │
        ▼
  scripts/build_unified_sentence_video_manifest.py
        │
        ▼
  data/manifests/unified_sentence_videos.json   ← COMPLETE
```

Today this track contains **one** African sentence-video corpus: **SignTalk Ghana**. AfriSign and Sign-Bibles are registered but not unified.

### 8.2 Dataset in the complete JSON

| dataset_id | language_code | Source | Videos | Labels |
|------------|---------------|--------|--------|--------|
| `signtalk_ghana` | gse | [SignTalk Ghana](https://www.kaggle.com/datasets/responsibleailab/signtalk-ghana) | 9,878 | `Metadata.xlsx` — English sentence + healthcare category |

**Filename pattern:** `{sentenceId}{variant}.mp4` (e.g. `1000A`, `1000B`). Suffixes **A–E** are **re-recordings** of the same sentence, not individual signs.

| Metric | Value |
|--------|-------|
| Total video rows | 9,878 |
| Unique `sentence_id` | 4,026 |
| Metadata sentences in xlsx | 4,031 |
| `level` | `sentence` |
| `label_type` | `translation` (English text) |
| `unified_label` | `gse::sent_{id}` (e.g. `gse::sent_1000`) |

**Word segmentation:** Published `Metadata.xlsx` does **not** include per-sign frame boundaries. Train with full-clip sequence models (CTC / seq2seq) or add annotations separately.

**Do not confuse with:** GSL UoM **frame** dataset (`gsl_images`, ~1M JPEGs) — planned as `unified_sentence_frames.json`, not this video manifest.

### 8.3 Build command

```bash
python scripts/build_unified_sentence_video_manifest.py
```

Refresh metadata only:

```bash
python scripts/build_unified_sentence_video_manifest.py --fetch-signtalk-metadata
```

### 8.4 Parsers

`signtalk.py`, `signtalk_metadata.py`

---

## 9. Shared sample schema

Every complete manifest has:

```json
{
  "metadata": {
    "name": "unified_images | unified_word_videos | unified_sentence_videos",
    "num_samples": 0,
    "by_language": {},
    "by_dataset": {},
    "schema_version": "1.0.0"
  },
  "samples": [ { "...": "..." } ]
}
```

**Common fields on each sample:**

| Field | Purpose |
|-------|---------|
| `sample_id` | Stable hash id |
| `storage_backend` | `kaggle`, `huggingface`, `figshare`, … |
| `kaggle_dataset` + `kaggle_path` | Kaggle API download path |
| `remote_url` | Direct URL (HF, Figshare) |
| `language_code`, `language_id` | Model conditioning |
| `modality` | `image` or `video` |
| `level` | `image`, `word`, or `sentence` |
| `task` | e.g. `static_sign_recognition`, `isolated_word_recognition`, `sentence_level_understanding` |
| `label`, `label_type` | gloss, translation, or none |
| `unified_label` | Scoped key — never mix languages blindly |
| `source_dataset`, `source_url` | Provenance |
| `metadata.downloaded` | Always `false` until streaming loaders exist |

**Preprocessing (stubs):** `src/data/preprocess/image.py`, `video.py` — word clips (32 frames), sentence clips (up to 128 frames).

**Loading:** `src/data/dataset.py` (`ManifestDataset`), `src/data/collate.py`

---

## 9. Pipeline D — Landmarks and RGB late fusion

**Full writeup:** [LANDMARK_PIPELINE_WRITEUP.md](LANDMARK_PIPELINE_WRITEUP.md)

### 9.1 Flow

```
inventory_ghsl_kaggle.json + inventory_ksl_hand_landmarks.json
        │
        ▼
build_unified_landmark_manifest.py  →  unified_landmarks.json
        │
unified_word_videos.json ──────────┐
                                   ▼
              build_rgb_landmark_pair_index.py  →  rgb_landmark_pairs.json
```

### 9.2 Datasets (`configs/landmark_datasets.json`)

| dataset_id | language_code | Format | Frames / files |
|------------|---------------|--------|----------------|
| `ghsl_openpose_keypoints` | gse | OpenPose 2D JSON | 133,007 (~1,198 glosses) |
| `ksl_hand_landmarks` | ksl | MediaPipe hand `.npy` | 1,636 (4 glosses: is, my, father, hello) |

### 9.3 Late-fusion pair index (built)

| Output | Clips | Join rule |
|--------|-------|-----------|
| `rgb_landmark_pairs_gse.json` | **1,198** | Landmark `paired_video_kaggle_path` == video `kaggle_path` |
| `rgb_landmark_pairs_ksl.json` | **0** | KSL videos use 30 eKitabu glosses; hand-landmark set uses 4 different glosses — **no overlap** |
| `rgb_landmark_pairs.json` | 1,198 | Combined |

### 9.4 Build commands

```bash
python scripts/fetch_ghsl_kaggle_inventory.py
python scripts/fetch_ksl_hand_landmarks_inventory.py
python scripts/build_unified_landmark_manifest.py
python scripts/build_rgb_landmark_pair_index.py
```

### 9.5 Load for training (local files under `data/raw/`)

```python
from pathlib import Path
from src.data.late_fusion_dataset import LateFusionClipDataset
from src.data.collate import collate_late_fusion_batch

ds = LateFusionClipDataset(
    Path("data/manifests/rgb_landmark_pairs_gse.json"),
    Path("data/raw"),
    language_code="gse",
    num_frames=32,
)
# batch = collate_late_fusion_batch([ds[i] for i in range(8)])
# → batch["pixels"], batch["pose"], batch["language_id"], batch["sign_class_id"]
```

**Code:** `src/data/preprocess/landmarks.py`, `src/data/late_fusion_dataset.py`, `collate_late_fusion_batch` in `src/data/collate.py`.

---

## 10. How the four pipelines relate (no accidental mixing)

```mermaid
flowchart LR
  subgraph img [Images]
    UI[unified_images.json]
    L1[level: image]
  end
  subgraph word [Word video]
    UWV[unified_word_videos.json]
    L2[level: word]
  end
  subgraph sent [Sentence video]
    USV[unified_sentence_videos.json]
    L3[level: sentence]
  end
  subgraph lm [Landmarks + fusion]
    RLP[rgb_landmark_pairs.json]
    L4[RGB + pose late fusion]
  end
  UI --> L1
  UWV --> L2
  USV --> L3
  RLP --> L4
  UWV --> L4
```

| Risk | Mitigation |
|------|------------|
| Same `language_code` (e.g. `gse`) in word and sentence | Filter on `source_dataset` and `level` |
| Same English word “GSL” in docs | **SignTalk** = sentence **video**; **GSL UoM** = sentence **frames** (not built) |
| Training on `remote_all_samples.json` | Use the three `unified_*.json` files instead |
| Global class index across languages | Use per-language vocab + `language_id` every forward pass |

---

## 11. Ghana / GSE — three different resources

| Resource | Modality | Manifest | Notes |
|----------|----------|----------|-------|
| GhSL word mp4 | Word video | `unified_word_videos.json` | ~1,198 isolated signs + OpenPose in landmarks |
| SignTalk Ghana | Sentence video | `unified_sentence_videos.json` | 9,878 clinical sentence clips |
| GSL UoM JPEGs | Sentence frames | *not built* | ~1M frames; future `unified_sentence_frames.json` |

---

## 12. Development work completed (data layer)

1. Remote inventory and merged file lists (`remote_inventory_merged.json`, ~37k refs in `remote_all_samples.json`).
2. Task split manifests (`remote_word_videos.json`, `remote_sentence_videos.json`, etc.).
3. **Unified images** — KSLC + NSI; Task Mate excluded.
4. **Unified word videos** — CASL, KSL, GhSL, SASL; GhSL inventory script; label sidecars in `data/cache/`.
5. **Unified sentence videos** — SignTalk + `Metadata.xlsx` join; variant parsing (A–E).
6. **Unified landmarks** — GhSL OpenPose + KSL hand npy.
7. **RGB + landmark pair index** — 1,198 GhSL fusion clips; `LateFusionClipDataset` + landmark preprocess.
8. Parsers, `ManifestDataset`, collate, preprocess under `src/data/`.
9. Documentation: this file + image / word / sentence / **landmark** writeups.

**Not done yet:** `data/vocabs/`, frozen splits (`data/splits/*_v1.json`), Kaggle/HF streaming at train time, encoder training loop, GSL frame manifest, AfriSign / Sign-Bibles unification.

---

## 13. Planned training stages (encoder — not implemented)

| Stage | Data manifest | Task |
|-------|---------------|------|
| 1 | `unified_images.json` | Static sign recognition (per-language gloss head) |
| 2 | `unified_word_videos.json` | Isolated word / gloss classification |
| 2b | `rgb_landmark_pairs_gse.json` | **Late fusion** RGB + OpenPose (GhSL) |
| 3 | `unified_sentence_videos.json` (+ future GSL frames) | Sequence / translation-style learning |
| 4+ | Multi-task mix | Controlled batch ratios; always pass `language_id` |

Loss and architecture are research decisions; the data layer only guarantees **consistent metadata** across sources.

---

## 14. Quick command reference

```bash
# Shared upstream (optional refresh)
python scripts/collect_remote_inventory.py --registry configs/dataset_registry.json --out data/manifests/remote_inventory_merged.json
python scripts/build_remote_manifests.py --inventory data/manifests/remote_inventory_merged.json --out-dir data/manifests

# Three complete manifests
python scripts/build_unified_image_manifest.py --fetch-kaggle-label-csv --refresh-hf
python scripts/fetch_ghsl_kaggle_inventory.py
python scripts/build_unified_word_video_manifest.py
python scripts/build_unified_sentence_video_manifest.py

# Landmarks + RGB late-fusion index
python scripts/fetch_ksl_hand_landmarks_inventory.py
python scripts/build_unified_landmark_manifest.py
python scripts/build_rgb_landmark_pair_index.py

# Summarize any manifest directory
python scripts/summarize_manifests.py --manifest-dir data/manifests
```

---

## 15. Dataset quick links

| Dataset | URL |
|---------|-----|
| KSLC images | https://www.kaggle.com/datasets/yonaschanie/kslc-dataset |
| Nigerian SL (HF) | https://huggingface.co/datasets/Lanfrica/sign-to-speech-for-sign-language-understanding-a-case-study-of-nigerian-sign-language |
| CASL-W60 | https://www.kaggle.com/datasets/mwakalucky/casl-w60 |
| KSL videos | https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos |
| GhSL | https://www.kaggle.com/datasets/jameszokah/ghsl-dataset |
| SASL place names | https://ufs.figshare.com/articles/dataset/SASL_Place-Name_Signs_Research_Data_Collection/29376494 |
| SignTalk Ghana | https://www.kaggle.com/datasets/responsibleailab/signtalk-ghana |
| GSL frames (UoM) | https://www.kaggle.com/datasets/uom190544e/gsl-dataset |
| SignTalk project | https://rail.knust.edu.gh/sign-talk/ |

---

*End of unified data pipeline document.*
