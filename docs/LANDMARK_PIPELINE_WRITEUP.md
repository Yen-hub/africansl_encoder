# Landmark Pipeline — Writeup (Word-Level, RGB Late Fusion)

**Project:** AfriSignEncoder  
**Canonical manifest:** `data/manifests/unified_landmarks.json`  
**Late-fusion index:** `data/manifests/rgb_landmark_pairs.json`  
**Config:** `configs/landmark_datasets.json`  
**Last updated:** 2026-06-02  

This document covers **pose / landmark** data for **word-level** sign recognition and **RGB + landmark late fusion** (your prior model design).

**Related:** [UNIFIED_DATA_PIPELINE.md](UNIFIED_DATA_PIPELINE.md) · [WORD_VIDEO_PIPELINE_WRITEUP.md](WORD_VIDEO_PIPELINE_WRITEUP.md)

---

## 1. Goal

- Catalog every **landmark file** (OpenPose JSON, MediaPipe `.npy`) without downloading the full Kaggle zips into git.
- Pair landmarks with **word-level RGB video** where possible for **late fusion** training.
- Keep landmarks in a **separate manifest** from `unified_word_videos.json` — same `language_code` can appear in both; filter by `source_dataset`.

---

## 2. Architecture

```mermaid
flowchart TB
  subgraph inv [Inventories]
    GHI["inventory_ghsl_kaggle.json"]
    KHI["inventory_ksl_hand_landmarks.json"]
  end

  subgraph build [Build landmarks]
    BLM["build_unified_landmark_manifest.py"]
    ULM["unified_landmarks.json"]
    GHI --> BLM
    KHI --> BLM
    BLM --> ULM
  end

  subgraph fusion [Late fusion index]
    UWV["unified_word_videos.json"]
    BLM --> ULM
    UWV --> BP["build_rgb_landmark_pair_index.py"]
    ULM --> BP
    BP --> GSE["rgb_landmark_pairs_gse.json"]
    BP --> KSL["rgb_landmark_pairs_ksl.json"]
    BP --> ALL["rgb_landmark_pairs.json"]
  end

  subgraph train [Training code]
    LF["LateFusionClipDataset"]
    COL["collate_late_fusion_batch"]
    ALL --> LF
    LF --> COL
  end
```

---

## 3. Configuration — `configs/landmark_datasets.json`

| dataset_id | language_code | Format | Source |
|------------|---------------|--------|--------|
| `ghsl_openpose_keypoints` | gse | OpenPose 2D JSON per frame | [jameszokah/ghsl-dataset](https://www.kaggle.com/datasets/jameszokah/ghsl-dataset) |
| `ksl_hand_landmarks` | ksl | MediaPipe hand `.npy` | [joanwachuka/ksl-hand-landmarks](https://www.kaggle.com/datasets/joanwachuka/ksl-hand-landmarks) |

**Also registered (not in unified landmarks yet):** `gsl_lexicon_openpose` (Zenodo) — word-level OpenPose lexicon only.

---

## 4. Primary deliverable — `unified_landmarks.json`

**Path:** `data/manifests/unified_landmarks.json`

| Metric | Value |
|--------|-------|
| `num_samples` | **134,643** |
| `num_labeled_gloss` | **134,643** |
| **gse** (GhSL OpenPose) | 133,007 frame JSONs |
| **ksl** (hand npy) | 1,636 files |

### GhSL OpenPose (word-level)

| Field | Value |
|-------|--------|
| Layout | `GSL_openpose_data/{GLOSS}/{GLOSS}_{frame}_keypoints.json` |
| Paired video | `metadata.paired_video_kaggle_path` → `GSL_openpose_data/{GLOSS}/{GLOSS}.mp4` |
| Gloss folders | ~1,198 (same lexicon as `ghsl_word_videos`) |
| Frames per sign | ~111 on average |
| Parser | `src/data/parsers/ghsl_openpose.py` (`parse_ghsl_keypoint_sample`) |

### KSL hand landmarks

| Field | Value |
|-------|--------|
| Layouts | `data_split/data_split/{train|val|test}/{gloss}/*.npy` and `dataset3/dataset2/{gloss_dir}/*.npy` |
| Glosses | e.g. is, my, father, hello (+ mapped folder names) |
| **Not** same Kaggle zip as `ksl_videos` | Join at **gloss** for fusion index |
| Parser | `src/data/parsers/ksl_hand_landmarks.py` |

---

## 5. Late-fusion pair index

**Script:** `scripts/build_rgb_landmark_pair_index.py`

| Output | Clips | Join rule |
|--------|-------|-----------|
| `rgb_landmark_pairs_gse.json` | ~1,198 | `paired_video_kaggle_path` == word video `kaggle_path` |
| `rgb_landmark_pairs_ksl.json` | **0** (current build) | eKitabu videos: 30 glosses; hand landmarks: only `is`, `my`, `father`, `hello` — **no shared gloss** |
| `rgb_landmark_pairs.json` | 1,198 | GhSL clips only until KSL vocab overlaps |

Each **clip** row:

```json
{
  "clip_id": "clip_...",
  "language_code": "gse",
  "unified_label": "gse::ABORTION",
  "label": "ABORTION",
  "rgb": {
    "kaggle_dataset": "jameszokah/ghsl-dataset",
    "kaggle_path": "GSL_openpose_data/ABORTION/ABORTION.mp4"
  },
  "landmark": {
    "format": "openpose",
    "num_frames": 112,
    "kaggle_paths": ["GSL_openpose_data/ABORTION/ABORTION_000000000000_keypoints.json", "..."]
  }
}
```

**CASL / SASL:** word **video** only today — no landmark rows; fusion phase is **gse** (best) and **ksl** (gloss join).

---

## 6. Build commands

### Step 1 — Inventories (once)

```bash
python scripts/fetch_ghsl_kaggle_inventory.py
python scripts/fetch_ksl_hand_landmarks_inventory.py
```

### Step 2 — Unified landmarks

```bash
python scripts/build_unified_landmark_manifest.py
```

### Step 3 — RGB + landmark pair index (late fusion)

```bash
python scripts/build_rgb_landmark_pair_index.py
```

### Step 4 — Download media locally (for training)

Place files under `data/raw/` matching `kaggle_path`, or use Kaggle API per path. Example (Ghana one file):

```bash
kaggle datasets download -d jameszokah/ghsl-dataset \
  -f "GSL_openpose_data/ABORTION/ABORTION_000000000000_keypoints.json" \
  -p data/raw/ghanaian/ghsl_openpose --quiet
```

---

## 7. Training code (load / collate)

| Module | Role |
|--------|------|
| `src/data/preprocess/landmarks.py` | OpenPose JSON → vector; sample `T` frames |
| `src/data/late_fusion_dataset.py` | `LateFusionClipDataset` — RGB + pose per clip |
| `src/data/collate.py` | `collate_late_fusion_batch` — batch `pixels`, `pose` |

**Example (local files required):**

```python
from pathlib import Path
from torch.utils.data import DataLoader

from src.data.late_fusion_dataset import LateFusionClipDataset
from src.data.collate import collate_late_fusion_batch

ds = LateFusionClipDataset(
    Path("data/manifests/rgb_landmark_pairs_gse.json"),
    Path("data/raw"),
    language_code="gse",
    require_local_files=True,
    num_frames=32,
)
loader = DataLoader(ds, batch_size=8, collate_fn=collate_late_fusion_batch)
batch = next(iter(loader))
# batch["pixels"]: (B, T, C, H, W)
# batch["pose"]: (B, T, D)
```

**Late fusion model (your design):**  
`embed_rgb = RGBTower(batch["pixels"])` · `embed_pose = PoseTower(batch["pose"])` · `logits = Head(concat(embed_rgb, embed_pose))`

---

## 8. Design rules

- **Do not** merge `unified_landmarks.json` into `unified_word_videos.json` — different row counts (frame vs clip).
- **Do** use `rgb_landmark_pairs_*.json` for fusion training.
- **Filter** `language_code` and `source_dataset` in samplers — never pool CASL class id with KSL.
- **GhSL:** prefer fusion index over manual gloss matching (exact video path pairing).
- **OpenPose noise:** consider masking low-confidence triples in a later preprocess pass.

---

## 9. Explicitly not in landmark manifest

| Resource | Why |
|----------|-----|
| SignTalk sentence video | Sentence-level video, not word OpenPose lexicon |
| CASL / SASL word video | No precomputed landmarks in repo (RGB-only or extract pose yourself) |
| `unified_images.json` | Static images, no pose track |
| GSL UoM 1M JPEG frames | Sentence **frame** track, not GhSL word OpenPose folders |

---

## 10. Quick links

| Dataset | URL |
|---------|-----|
| GhSL (video + OpenPose) | https://www.kaggle.com/datasets/jameszokah/ghsl-dataset |
| KSL hand landmarks | https://www.kaggle.com/datasets/joanwachuka/ksl-hand-landmarks |
| KSL word videos | https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos |
| GSL lexicon OpenPose (Zenodo) | https://zenodo.org/records/4533753 |

---

*See also: [UNIFIED_DATA_PIPELINE.md](UNIFIED_DATA_PIPELINE.md) § Pipeline D — Landmarks.*
