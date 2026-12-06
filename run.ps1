param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Arguments
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot
$SdkRoot = if ($env:ROCM_TEST_ROOT) { $env:ROCM_TEST_ROOT } else { 'C:\ROCm-Test' }
$Python = Join-Path $SdkRoot '.venv\Scripts\python.exe'
$Hipcc = Join-Path $SdkRoot '.venv\Scripts\hipcc.exe'

if (-not (Test-Path -LiteralPath $Python)) {
    throw "ROCm Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $Hipcc)) {
    Write-Warning "HIP compiler not found: $Hipcc. Rust will run, and HIP checks will report UNSUPPORTED."
}

$env:ROCM_TEST_ROOT = $SdkRoot
$env:CARGO_TARGET_DIR = Join-Path $ProjectRoot 'target\runner'
$CoreBin = Join-Path $SdkRoot '.venv\Lib\site-packages\_rocm_sdk_core\bin'
$LibraryBin = Join-Path $SdkRoot '.venv\Lib\site-packages\_rocm_sdk_libraries\bin'
$LlvmBin = Join-Path $SdkRoot '.venv\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin'
$env:PATH = "$SdkRoot\.venv\Scripts;$CoreBin;$LibraryBin;$LlvmBin;$env:PATH"

$CargoArguments = @('run', '--release', '--manifest-path', (Join-Path $ProjectRoot 'Cargo.toml'), '--')
if ($Arguments -and $Arguments.Count -gt 0) {
    $CargoArguments += $Arguments
}
& cargo @CargoArguments
exit $LASTEXITCODE

