$ErrorActionPreference='Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if(Test-Path -LiteralPath '.\suite-runs\pro2\pause.flag'){ throw 'Pause marker present' }
    & .\.venv\Scripts\python.exe -c "from filelock import FileLock; l=FileLock('.suite.lock',timeout=0);l.acquire();l.release()"
    if($LASTEXITCODE -ne 0){throw 'Another suite is running'}
    $used=(Get-Content -LiteralPath .\suite-runs\pro2\attempts.jsonl | Measure-Object).Count
    $auditLog = '.\experiment-logs\request-audit\attempts.jsonl'
    if (Test-Path -LiteralPath $auditLog) {
        $used += (Get-Content -LiteralPath $auditLog | Measure-Object).Count
    }
    $pythonTrial = '.\experiment-logs\qa-python10\attempts.jsonl'
    if (Test-Path -LiteralPath $pythonTrial) {
        $used += (Get-Content -LiteralPath $pythonTrial | Measure-Object).Count
    }
    $left=250000-$used
    if($left -le 0){throw 'budget exhausted'}
    Write-Output "Prior attempts $used, remaining $left"
    & .\Run-ACON.ps1 -Mode Live -Stage RiskAblate -Bench AppWorld -Profile pro2 -RunId pro2 -MaxCalls $left -Workers 2 -SpendPlan
} finally {
    Pop-Location
}
