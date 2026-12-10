param(
    [string]$RepoUrl = "https://github.com/adimhsd/indobert-absa-deceptive-review-trust.git",
    [string]$Branch = "main",
    [string]$CommitMessage = "Update reproducible pipeline, tables, figures, and references"
)

$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoDir

Write-Host "=== Push Research Artifacts to GitHub ===" -ForegroundColor Cyan
Write-Host "Folder : $RepoDir"
Write-Host "Remote : $RepoUrl"
Write-Host "Branch : $Branch"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "Git is not installed or not in PATH."
}

if (-not (Test-Path ".git")) {
    git init
    if ($LASTEXITCODE -ne 0) { throw "git init failed." }
}

git branch -M $Branch

$existingOrigin = git remote get-url origin 2>$null
if ($LASTEXITCODE -eq 0) {
    if ($existingOrigin -ne $RepoUrl) {
        git remote set-url origin $RepoUrl
    }
} else {
    git remote add origin $RepoUrl
}

Write-Host "`nStaging files..." -ForegroundColor Yellow
git add -A

$status = git status --porcelain
if ([string]::IsNullOrWhiteSpace($status)) {
    Write-Host "No new changes to commit." -ForegroundColor Green
} else {
    git commit -m $CommitMessage
    if ($LASTEXITCODE -ne 0) { throw "git commit failed." }
}

Write-Host "`nPushing to $RepoUrl ($Branch)..." -ForegroundColor Yellow
git push -u origin $Branch
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nPush failed. Make sure the repository exists on GitHub and you are authenticated." -ForegroundColor Red
    exit 1
}

Write-Host "`nDone! Repository is live at: $($RepoUrl -replace '\.git$','')" -ForegroundColor Green
