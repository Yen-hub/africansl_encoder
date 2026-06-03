# Sentence-Level Video Pipeline — Writeup

**Project:** Multilingual African Sign Language Encoder  
**Repository:** `africansl_encoder/`  
**Canonical manifest:** `data/manifests/unified_sentence_videos.json`  
**Last updated:** 2026-06-02  

This document mirrors `docs/WORD_VIDEO_PIPELINE_WRITEUP.md` for **continuous sentence-level sign videos**. Media is **not** downloaded; training uses Kaggle API paths at runtime.

**Related (not sentence video):** GSL UoM **frame sequences** (~1M JPEGs) are a separate track → future `unified_sentence_frames.json` (`configs/image_datasets.json`, `gsl_frames.py`).

---

## 1. Goal

One JSON catalog for **sentence-level video** in the African encoder pipeline:

- Every row is one **continuous sign-language video** (`.mp4`, `.mkv`).
- Each row has **`language_code`**, **`language_id`**, English **`label`** (sentence text), **`unified_label`** (`gse::sent_{id}`), and **`storage_backend: kaggle`**.
- **No per-sign time boundaries** in the published Kaggle metadata — see §8.

**Not in this file:** isolated word videos (`unified_word_videos.json`), static images, landmarks, sensor data, AfriSign / Sign-Bibles (not yet unified).

---

## 2. Architecture

```mermaid
flowchart TB
  subgraph config [Configuration]
    DR["configs/dataset_registry.json"]
    SV["configs/sentence_video_datasets.json"]
    LG["configs/languages.json"]
  end

  subgraph sources [Remote sources]
    RSV["remote_sentence_videos.json"]
    CACHE["data/cache/signtalk_ghana/Metadata.xlsx"]
  end

  subgraph build [Build]
    BSV["scripts/build_unified_sentence_video_manifest.py"]
    USV["data/manifests/unified_sentence_videos.json"]
  end

  DR --> BSV
  SV --> BSV
  LG --> BSV
  RSV --> BSV
  CACHE --> BSV
  BSV --> USV
```

---

## 3. Configuration

### 3.1 `configs/sentence_video_datasets.json`

| dataset_id | language_code | Source |
|------------|---------------|--------|
| `signtalk_ghana` | `gse` | Kaggle `responsibleailab/signtalk-ghana` |

### 3.2 `configs/languages.json`

| language_code | language_id | Sentence video |
|---------------|-------------|----------------|
| gse | 2 | SignTalk Ghana |

(GhSL **word** videos and SignTalk **sentence** videos both use `gse` — filter on `source_dataset` and `level` in training.)

---

## 4. Primary deliverable — `unified_sentence_videos.json`

**Path:** `data/manifests/unified_sentence_videos.json` (~8–9 MB)

### 4.1 Metadata (2026-06-02 build)

| Field | Value |
|-------|--------|
| `num_samples` | **9,878** |
| `num_labeled_translation` | **9,878** |
| `num_unique_sentence_ids` | **4,026** |
| `num_with_kaggle_path` | 9,878 |

**By language:** `gse` → 9,878  

**By dataset:** `signtalk_ghana` → 9,878  

**Recording variants** (suffix letter on filename — re-recordings, **not** words):

| Variant | Videos |
|---------|--------|
| A | 2,017 |
| B | 2,000 |
| C | 2,012 |
| D | 1,798 |
| E | 2,050 |
| Z | 1 |

### 4.2 Count reconciliation

| Source | In manifest | Kaggle inventory | Note |
|--------|-------------|------------------|------|
| SignTalk Ghana | 9,878 | 9,877 mp4 + 1 mkv | All sentence clips under `SignTalk-GH/Videos/` |
| Metadata sentences | 4,031 rows in xlsx | — | 4,026 IDs match at least one video |

~2.4 videos per sentence on average (variants A–E).

### 4.3 Supporting files

| File | Role |
|------|------|
| `data/manifests/remote_sentence_videos.json` | Input listing (no sentence text) |
| `data/cache/signtalk_ghana/Metadata.xlsx` | `Sentence ID`, `Sentence Text`, `Category` |
| `data/manifests/remote_inventory_merged.json` | Optional rebuild via `--use-inventory` |

---

## 5. Dataset — SignTalk-GH (Ghanaian Sign Language, healthcare)

| Field | Value |
|-------|--------|
| **Link** | https://www.kaggle.com/datasets/responsibleailab/signtalk-ghana |
| **Kaggle slug** | `responsibleailab/signtalk-ghana` |
| **language_code** | `gse` · **language_id** `2` |
| **License** | CC BY 4.0 |
| **Domain** | Healthcare |
| **Layout** | `SignTalk-GH/Videos/{sentenceId}{variant}.mp4` (e.g. `1000A.mp4`, `1000B.mp4`) |
| **Labels** | `SignTalk-GH/Metadata.xlsx` — English sentence + category |
| **Parser** | `src/data/parsers/signtalk.py`, `signtalk_metadata.py` |
| **Project** | [RAIL Sign-Talk](https://rail.knust.edu.gh/sign-talk/) |

### Filename convention

- **`1000A`** → sentence ID `1000`, variant `A` (second recording of the same sentence).
- Variants are **not** glosses or words — do not feed this manifest into word-level classifiers without relabeling.

### Metadata columns (published xlsx)

| Column | Example |
|--------|---------|
| Sentence ID | `1000` |
| Sentence Text | `This light will feel bright but won't harm you.` |
| Category | `General hospital interactions` (26 healthcare themes) |

---

## 6. Unified sample schema

```json
{
  "sample_id": "sent_signtalk_ghana_gse_signtalk_gh_videos_1000a_mp4__0f785a98a2",
  "storage_backend": "kaggle",
  "kaggle_dataset": "responsibleailab/signtalk-ghana",
  "kaggle_path": "SignTalk-GH/Videos/1000A.mp4",
  "file_name": "SignTalk-GH/Videos/1000A.mp4",
  "file_size_bytes": 2565929,
  "language": "Ghanaian Sign Language",
  "language_code": "gse",
  "language_id": 2,
  "country": "Ghana",
  "modality": "video",
  "level": "sentence",
  "task": "sentence_level_understanding",
  "label": "This light will feel bright but won't harm you.",
  "label_type": "translation",
  "unified_label": "gse::sent_1000",
  "source_dataset": "signtalk_ghana",
  "source_url": "https://www.kaggle.com/datasets/responsibleailab/signtalk-ghana",
  "domain": "healthcare",
  "license": "CC BY 4.0",
  "metadata": {
    "downloaded": false,
    "sentence_id": 1000,
    "sentence_variant": "A",
    "sentence_category": "General hospital interactions",
    "n_words": 10,
    "has_word_segmentation": false,
    "word_segmentation_note": "Published Metadata.xlsx has sentence text only, not per-sign timestamps."
  }
}
```

### Design rules

- **`unified_label`** — `gse::sent_{sentence_id}` so the same sentence shared across variants A–E maps to one logical label key (not English text — avoids punctuation collisions).
- **`label`** — full English **translation** string for seq2seq / captioning.
- **`sign_class_id`** — not used for sentence training (no per-gloss class index); use sequence losses (CTC) or text tokenizers instead.
- **`metadata.downloaded`** — always `false` until streaming loaders exist.

---

## 7. Scripts — step-by-step

### Step 1 — Build unified sentence videos (main command)

```bash
python scripts/build_unified_sentence_video_manifest.py
```

Defaults:

- Input: `data/manifests/remote_sentence_videos.json`
- Metadata: `data/cache/signtalk_ghana/Metadata.xlsx` (auto-loaded if present)
- Output: `data/manifests/unified_sentence_videos.json`

### Step 2 — Refresh metadata from Kaggle (no videos)

```bash
python scripts/build_unified_sentence_video_manifest.py --fetch-signtalk-metadata
```

### Step 3 — Rebuild from merged inventory

```bash
python scripts/build_unified_sentence_video_manifest.py --use-inventory
```

### Step 4 — Training preprocessing

`src/data/preprocess/video.py` → `preprocess_sentence_video()` caps at **128 frames**, preserves temporal order. Use variable-length batching or padding in `src/data/collate.py`.

### Step 5 — Vocab / splits (planned)

Sentence training typically uses **text tokenizers** or **CTC over gloss vocab**, not `build_gloss_vocabs.py` (word-level). Planned: `data/splits/sentence_videos_v1.json` by `sentence_id` (hold out all variants of a sentence together).

---

## 8. Word segmentation — what is and is not available

| Question | Answer |
|----------|--------|
| Can we split each mp4 into isolated **word** clips from Kaggle files? | **No** — published `Metadata.xlsx` has no start/end frames per sign. |
| What do filename suffixes A–E mean? | **Re-recordings** of the same `sentence_id`, not words. |
| README mentions frame-level sign boundaries? | Described in dataset docs; **not** in the xlsx shipped on Kaggle. Contact RAIL / dataset authors for extended annotations. |
| Practical training without cuts? | **CTC**, attention-based **sign-to-text**, or contrastive **sentence embeddings** on full clips. |
| Weak alternatives? | Motion segmentation on pose; align English tokens uniformly (baseline only); match segments to GhSL **word** lexicon via detector (noisy). |

Do **not** merge this manifest into `unified_word_videos.json` — `build_unified_word_video_manifest.py` explicitly skips `signtalk_ghana`.

---

## 9. Parsers

| dataset_id | Module | What it sets |
|------------|--------|--------------|
| `signtalk_ghana` | `signtalk.py`, `signtalk_metadata.py` | `sentence_id`, variant, English text, category, `unified_label` |

Registry: `src/data/parsers/__init__.py` → `PARSERS["signtalk_ghana"]`.

---

## 10. Keeping languages and tasks separate

```mermaid
flowchart LR
  subgraph word [Word track]
    WV[unified_word_videos.json]
    WV --> WTask[isolated_word_recognition]
  end
  subgraph sent [Sentence track]
    SV[unified_sentence_videos.json]
    SV --> STask[sentence_level_understanding]
  end
  WV -.->|same language_code gse| SV
```

- Filter: `level == "sentence"` **and** `source_dataset == "signtalk_ghana"`.
- GhSL **word** mp4 (`ghsl_word_videos`) shares `gse` but different `source_dataset`, `level`, and manifest.
- Stage 3 training (see `DATA_PIPELINE_WRITEUP.md`): sentence video + optional GSL **frames** manifest later — not mixed with KSLC/NSI image batches.

---

## 11. Explicitly NOT in sentence-video manifest

| Resource | Why excluded |
|----------|--------------|
| CASL / KSL / GhSL word mp4 / SASL | **Word** level → `unified_word_videos.json` |
| GSL UoM JPEG sequences | **Frame** modality → future `unified_sentence_frames.json` |
| GhSL OpenPose `sentence/` JSON | **Landmarks** → `unified_landmarks.json` |
| AfriSign / Sign-Bibles | Registered; not inventoried / unified yet |
| RWTH-PHOENIX | German DGS; non-African baseline only |

---

## 12. Quick reference — links

| Dataset | URL |
|---------|-----|
| SignTalk Ghana | https://www.kaggle.com/datasets/responsibleailab/signtalk-ghana |
| RAIL Sign-Talk project | https://rail.knust.edu.gh/sign-talk/ |

---

*See also: `docs/DATA_PIPELINE_WRITEUP.md`, `docs/WORD_VIDEO_PIPELINE_WRITEUP.md`, `README.md`, `COLAB_PSC_RUNBOOK.md`.*
