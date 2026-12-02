<#
Windows equivalent of the Makefile.
Usage: .\make.ps1 <install|venv|lock|test|lint|format|hooks|clean>
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet('install', 'venv', 'lock', 'test', 'lint', 'format', 'hooks', 'clean')]
    [string]$Task = 'test'
)

$ErrorActionPreference = 'Continue' # native stderr (warnings) must not abort; exit codes are checked
Set-Location $PSScriptRoot
$VenvPy = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

function Invoke-Step {
    param([scriptblock]$Command)
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Step failed with exit code $LASTEXITCODE" }
}

switch ($Task) {
    'venv' {
        if (-not (Test-Path $VenvPy)) { Invoke-Step { py -3.11 -m venv .venv } }
    }
    'install' {
        if (-not (Test-Path $VenvPy)) { Invoke-Step { py -3.11 -m venv .venv } }
        Invoke-Step { & $VenvPy -m pip install --upgrade pip }
        Invoke-Step { & $VenvPy -m pip install -r requirements.txt }
        Invoke-Step { & $VenvPy -m pre_commit install --install-hooks }
        Invoke-Step { & $VenvPy -m pre_commit install --hook-type pre-push }
        Invoke-Step { & $VenvPy -m nbstripout --install }
    }
    'lock' {
        Invoke-Step { & $VenvPy -m pip install pip-tools }
        Invoke-Step { & $VenvPy -m piptools compile --strip-extras --upgrade --output-file requirements.txt requirements.in }
    }
    'test' { Invoke-Step { & $VenvPy -m pytest } }
    'lint' {
        Invoke-Step { & $VenvPy -m ruff check . }
        Invoke-Step { & $VenvPy -m black --check . }
    }
    'format' {
        Invoke-Step { & $VenvPy -m ruff check --fix . }
        Invoke-Step { & $VenvPy -m black . }
    }
    'hooks' { Invoke-Step { & $VenvPy -m pre_commit run --all-files } }
    'clean' {
        foreach ($p in '.pytest_cache', '.ruff_cache', '.coverage', 'htmlcov') {
            if (Test-Path $p) { Remove-Item -Recurse -Force $p }
        }
    }
}
