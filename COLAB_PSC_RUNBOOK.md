# Colab and PSC Runbook

This runbook starts with data gathering only. Model training comes after the manifests are clean.

## 0. Metadata-Only Inventory First

Run this before downloading heavy files:

```bash
python africansl_encoder/scripts/collect_remote_inventory.py \
  --registry africansl_encoder/configs/dataset_registry.json \
  --out africansl_encoder/data/manifests/remote_inventory_merged.json
```

This uses APIs to list files, sizes, and remote URLs where possible. It does not download the media. Kaggle still requires `kaggle.json`; gated Hugging Face datasets require a token.

Convert that inventory into remote task manifests:

```bash
python africansl_encoder/scripts/build_remote_manifests.py \
  --inventory africansl_encoder/data/manifests/remote_inventory_merged.json \
  --out-dir africansl_encoder/data/manifests
```

## 1. Create Folders

From the project root:

```bash
python africansl_encoder/scripts/make_raw_dirs.py \
  --registry africansl_encoder/configs/dataset_registry.json \
  --raw-root africansl_encoder/data/raw
```

## 2. Download Kaggle Datasets

In Colab, upload `kaggle.json` from your Kaggle account, then:

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
pip install kaggle
```

Download each dataset into its registry folder:

```bash
kaggle datasets download -d mwakalucky/casl-w60 -p africansl_encoder/data/raw/casl/casl_w60 --unzip
kaggle datasets download -d ekitabu/kenyan-sign-language-videos -p africansl_encoder/data/raw/kenyan/ksl_videos --unzip
kaggle datasets download -d ahmedmesslmani01/task-mate-kenyan-sign-language-classification -p africansl_encoder/data/raw/kenyan/task_mate_ksl_images --unzip
kaggle datasets download -d joanwachuka/ksl-hand-landmarks -p africansl_encoder/data/raw/kenyan/ksl_hand_landmarks --unzip
kaggle datasets download -d yonaschanie/kslc-dataset -p africansl_encoder/data/raw/kenyan/kslc_images --unzip
kaggle datasets download -d responsibleailab/signtalk-ghana -p africansl_encoder/data/raw/ghanaian/signtalk_ghana --unzip
kaggle datasets download -d jameszokah/ghsl-dataset -p africansl_encoder/data/raw/ghanaian/ghsl_word_videos --unzip
kaggle datasets download -d uom190544e/gsl-dataset -p africansl_encoder/data/raw/ghanaian/gsl_images --unzip
```

Some datasets may require accepting conditions on the website before the Kaggle API can download them.

## 3. Download Zenodo Ghanaian Lexicon

```bash
mkdir -p africansl_encoder/data/raw/ghanaian/gsl_lexicon_openpose
wget -O africansl_encoder/data/raw/ghanaian/gsl_lexicon_openpose/GSL_openpose_data.zip \
  https://zenodo.org/records/4533753/files/GSL_openpose_data.zip?download=1
unzip africansl_encoder/data/raw/ghanaian/gsl_lexicon_openpose/GSL_openpose_data.zip \
  -d africansl_encoder/data/raw/ghanaian/gsl_lexicon_openpose
```

## 4. Download Figshare SASL Place Names

Use the Figshare page download button if direct download changes:

```text
https://ufs.figshare.com/articles/dataset/SASL_Place-Name_Signs_Research_Data_Collection/29376494
```

Extract the files into:

```text
africansl_encoder/data/raw/south_african/sasl_place_names
```

## 5. Download Hugging Face Nigerian Dataset

This dataset is gated. Accept access conditions on Hugging Face first, then use:

```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli download \
  Lanfrica/sign-to-speech-for-sign-language-understanding-a-case-study-of-nigerian-sign-language \
  --repo-type dataset \
  --local-dir africansl_encoder/data/raw/nigerian/sign_to_speech
```

## 6. Optional Pretraining Data

AfriSign:

```bash
git clone https://github.com/ShesterG/AfriSign.git \
  africansl_encoder/data/raw/external_pretrain/afrisign
```

Sign Bibles can be streamed later with Hugging Face datasets. Do not download all of it unless you have enough storage.

## 7. Build Global Manifests

```bash
python africansl_encoder/scripts/build_global_manifests.py \
  --registry africansl_encoder/configs/dataset_registry.json \
  --raw-root africansl_encoder/data/raw \
  --out-dir africansl_encoder/data/manifests
```

For remote-first training, prefer the unified manifests (no full download):

```bash
python scripts/build_unified_image_manifest.py --fetch-kaggle-label-csv --refresh-hf
python scripts/build_unified_word_video_manifest.py
python scripts/build_unified_sentence_video_manifest.py
```

Canonical outputs: `unified_images.json`, `unified_word_videos.json`, `unified_sentence_videos.json`, `unified_landmarks.json`.

`build_global_manifests.py` only needed when files exist under `data/raw/` (creates local-path manifests).

## 8. Copy Into Unified Buckets

Only do this if you want physical merged folders. For large datasets, manifests alone are better.

```bash
python africansl_encoder/scripts/build_global_manifests.py \
  --registry africansl_encoder/configs/dataset_registry.json \
  --raw-root africansl_encoder/data/raw \
  --out-dir africansl_encoder/data/manifests \
  --processed-root africansl_encoder/data/processed \
  --copy-files
```
