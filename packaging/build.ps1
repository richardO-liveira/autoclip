#Requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

$PyInstaller = Join-Path $Root ".venv\Scripts\pyinstaller.exe"
if (-not (Test-Path $PyInstaller)) {
    throw "PyInstaller não encontrado em '$PyInstaller'. Instale com: pip install -e '.[dev,gui,build]'"
}

Write-Host "==> Limpando diretórios build/ e dist/AutoClip..."
$BuildDir = Join-Path $Root "build"
$DistDir = Join-Path $Root "dist\AutoClip"
if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
if (Test-Path $DistDir) { Remove-Item -Recurse -Force $DistDir }

Write-Host "==> Empacotando AutoClip.exe via PyInstaller..."
$PrevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $PyInstaller --noconfirm --clean (Join-Path $Root "packaging\autoclip.spec") 2>&1 | ForEach-Object { "$_" }
    $PyInstallerExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $PrevEAP
}
if ($PyInstallerExit -ne 0) {
    throw "PyInstaller falhou com código $PyInstallerExit"
}

$ExePath = Join-Path $DistDir "AutoClip.exe"
if (-not (Test-Path $ExePath)) {
    throw "Executável esperado não foi gerado: $ExePath"
}

Write-Host "==> Executando verificação --self-test no executável empacotado (ambiente isolado)..."
$TempAppDir = Join-Path ([System.IO.Path]::GetTempPath()) ("autoclip-selftest-" + [Guid]::NewGuid().ToString("N"))
$TempOutDir = Join-Path $TempAppDir "out"
$SelfTestOutFile = Join-Path $TempAppDir "selftest.stdout.json"
$SelfTestErrFile = Join-Path $TempAppDir "selftest.stderr.log"
New-Item -ItemType Directory -Force -Path $TempAppDir, $TempOutDir | Out-Null

$PrevAppDir = $env:AUTOCLIP_APP_DIR
$PrevOutDir = $env:AUTOCLIP_OUTPUT_DIR
$PrevDataDir = $env:AUTOCLIP_DATA_DIR
$PrevDbPath = $env:AUTOCLIP_DB_PATH
$PrevPresetsDir = $env:AUTOCLIP_PRESETS_DIR
try {
    $env:AUTOCLIP_APP_DIR = $TempAppDir
    $env:AUTOCLIP_OUTPUT_DIR = $TempOutDir
    $env:AUTOCLIP_DATA_DIR = $TempAppDir
    $env:AUTOCLIP_DB_PATH = (Join-Path $TempAppDir "autoclip.db")
    $env:AUTOCLIP_PRESETS_DIR = (Join-Path $TempAppDir "presets")
    $Proc = Start-Process -FilePath $ExePath -ArgumentList "--self-test" -Wait -PassThru -RedirectStandardOutput $SelfTestOutFile -RedirectStandardError $SelfTestErrFile
    $SelfTestRaw = if (Test-Path $SelfTestOutFile) { [System.IO.File]::ReadAllText($SelfTestOutFile).Trim() } else { "" }
    $SelfTestErr = if (Test-Path $SelfTestErrFile) { [System.IO.File]::ReadAllText($SelfTestErrFile).Trim() } else { "" }
    if ($Proc.ExitCode -ne 0) {
        throw "AutoClip.exe --self-test falhou com código $($Proc.ExitCode). Stderr: $SelfTestErr"
    }
    $SelfTestJson = $SelfTestRaw | ConvertFrom-Json
    if (-not ($SelfTestJson.ok -and $SelfTestJson.imports_ok -and $SelfTestJson.web_assets_ok -and $SelfTestJson.ffmpeg_ok -and $SelfTestJson.face_model_ok -and $SelfTestJson.face_embedder_ok)) {
        throw "AutoClip.exe --self-test retornou pré-requisitos inválidos: $SelfTestRaw"
    }
    Write-Host $SelfTestRaw
} finally {
    if ($null -eq $PrevAppDir) { Remove-Item Env:AUTOCLIP_APP_DIR -ErrorAction SilentlyContinue } else { $env:AUTOCLIP_APP_DIR = $PrevAppDir }
    if ($null -eq $PrevOutDir) { Remove-Item Env:AUTOCLIP_OUTPUT_DIR -ErrorAction SilentlyContinue } else { $env:AUTOCLIP_OUTPUT_DIR = $PrevOutDir }
    if ($null -eq $PrevDataDir) { Remove-Item Env:AUTOCLIP_DATA_DIR -ErrorAction SilentlyContinue } else { $env:AUTOCLIP_DATA_DIR = $PrevDataDir }
    if ($null -eq $PrevDbPath) { Remove-Item Env:AUTOCLIP_DB_PATH -ErrorAction SilentlyContinue } else { $env:AUTOCLIP_DB_PATH = $PrevDbPath }
    if ($null -eq $PrevPresetsDir) { Remove-Item Env:AUTOCLIP_PRESETS_DIR -ErrorAction SilentlyContinue } else { $env:AUTOCLIP_PRESETS_DIR = $PrevPresetsDir }
    if (Test-Path $TempAppDir) { Remove-Item -Recurse -Force $TempAppDir -ErrorAction SilentlyContinue }
}
Write-Host "==> Build finalizado com sucesso em: $ExePath"
