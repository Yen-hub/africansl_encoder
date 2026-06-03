# Create GitHub repo and push (run after: gh auth login)
# Usage: .\scripts\push_to_github.ps1
# Optional: .\scripts\push_to_github.ps1 -RepoName AfriSignEncoder

param(
    [string]$RepoName = "africansl_encoder"
)

$gh = "$env:ProgramFiles\GitHub CLI\gh.exe"
if (-not (Test-Path $gh)) {
    Write-Error "GitHub CLI not found. Install from https://cli.github.com/"
    exit 1
}

Set-Location (Split-Path $PSScriptRoot -Parent)

& $gh auth status
if ($LASTEXITCODE -ne 0) {
    Write-Host "Run: gh auth login"
    exit 1
}

git branch -M main
& $gh repo create $RepoName --public --source=. --remote=origin --push
if ($LASTEXITCODE -eq 0) {
    & $gh repo view --web
}
