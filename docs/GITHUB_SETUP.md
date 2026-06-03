# Push this repository to GitHub

The project is set up with **Git LFS** for `data/manifests/unified_landmarks.json` (~159 MB).

## One-time: log in to GitHub CLI

```powershell
& "$env:ProgramFiles\GitHub CLI\gh.exe" auth login
```

Choose: GitHub.com → HTTPS → Login with browser.

## Create repo and push (first time)

From the project root (`africansl_encoder/`):

```powershell
cd c:\Users\lucia\Downloads\africansl_encoder

# Create public repo under your account (change name if taken)
& "$env:ProgramFiles\GitHub CLI\gh.exe" repo create africansl_encoder --public --source=. --remote=origin --push
```

If the repo name is taken, use e.g. `AfriSignEncoder` or `africansl-encoder`:

```powershell
& "$env:ProgramFiles\GitHub CLI\gh.exe" repo create AfriSignEncoder --public --source=. --remote=origin --push
```

## Manual alternative (no `gh`)

1. On https://github.com/new create an empty repository (no README).
2. Then:

```powershell
cd c:\Users\lucia\Downloads\africansl_encoder
git remote add origin https://github.com/YOUR_USERNAME/africansl_encoder.git
git branch -M main
git push -u origin main
```

## Later updates

```powershell
git add -A
git commit -m "Describe your change"
git push
```

## What is included in the repo

- All `configs/`, `scripts/`, `src/`
- All `docs/` writeups
- All `data/manifests/*.json` (LFS for `unified_landmarks.json`)
- `data/cache/` label sidecars (CSV, PDF, xlsx; optional large zips)
- `data/raw/**/_SOURCE.txt` placeholders (not full video/image downloads)

## LFS note

Git LFS bandwidth/storage limits apply on free GitHub accounts. If push fails on LFS, install [Git LFS](https://git-lfs.com/) and run `git lfs install` before pushing.
