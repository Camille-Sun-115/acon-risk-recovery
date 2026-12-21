[CmdletBinding()]
param(
    [ValidateSet('Plan','Check','Smoke','Live','Summary','Setup','Weights','WikiSetup','WikiServer','Train','Test','Doctor','Pack','Status','Results')]
    [string]$Mode = 'Plan',
    [ValidateSet('Pilot','Baselines','Fit','Main','Ablate','Alt','Export','Student','All','Collect','Compare','PlanB','RiskPilot','RiskFull','RiskAblate')]
    [string]$Stage = 'Pilot',
    [ValidateSet('h-prompt','h-ut','h-co','o-prompt','o-ut','o-co')][string]$Arm = 'h-prompt',
    [ValidateRange(0,100)][int]$TrainCount = 10,
    [ValidateSet('All','AppWorld','OfficeBench','8QA')]
    [string]$Bench = 'All',
    [string]$Profile = 'pro2',
    [string]$RunId = 'pro2',
    [string]$Model = 'gpt-6.1-terra',
    [string]$Optimizer = 'gpt-6.1-terra',
    [string]$Alternative = 'o3',
    [ValidateSet('q8','q14','phi','all')][string]$Student = 'q8',
    [ValidateSet('compressor','agent','both')][string]$Role = 'both',
    [ValidateRange(1,10000000)][int]$MaxCalls = 400,
    [ValidateRange(0,168)][int]$Limit = 0,
    [ValidateRange(1,10)][int]$Candidates = 5,
    [ValidateRange(0.0,1.0)][double]$CostWeight = 0.1,
    [ValidateSet(1,2)][int]$Workers = 1,
    [string]$Python,
    [switch]$SpendPlan
)
$ErrorActionPreference = 'Stop'
$live = $Mode -eq 'Live'
if ($live -and -not $SpendPlan -and -not ($Stage -eq 'Student' -and $Role -eq 'agent')) { throw 'Live requests require -SpendPlan. Use -Mode Plan for a preview.' }
if ($SpendPlan -and -not $live) { throw '-SpendPlan only applies to Live.' }
if (-not $Python) {
    $Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python)) {
        $Python = Join-Path $PSScriptRoot '.venv/bin/python'
    }
}
function Invoke-AconPython {
    param([string[]]$Parameters)
    & $Python -X utf8 @Parameters
    if ($LASTEXITCODE -ne 0) { throw "ACON stopped with exit code $LASTEXITCODE. Inspect the message above. Keep the RunId to resume." }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Mode -in @('Status','Pack','Results')) {
        if ($Mode -ne 'Results' -and ($Bench -eq 'All' -or $Role -eq 'both')) {
            throw 'Specify one benchmark and one role, for example -Bench AppWorld -Role compressor.'
        }
        $params = @('kaggle_pack.py',$Mode.ToLowerInvariant(),'--run-id',$RunId)
        if ($Mode -ne 'Results') {
            $params += @('--bench',$Bench.ToLowerInvariant(),'--arm',$Arm.ToLowerInvariant(),
                '--role',$Role.ToLowerInvariant(),'--train-count',"$TrainCount")
        }
        Invoke-AconPython -Parameters $params
        return
    }
    if ($Stage -eq 'Collect' -and $Bench -eq 'All') { throw 'Select one -Bench for Collect.' }
    if ($Mode -eq 'Setup') {
        if (-not (Test-Path -LiteralPath $Python)) {
            & py -3.12 -m venv .venv
            if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 or supply -Python.' }
            $Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
        }
        Invoke-AconPython -Parameters @('-m','pip','install','-r','requirements-suite.txt')
        Invoke-AconPython -Parameters @('suite_setup.py')
        return
    }
    if ($Mode -eq 'WikiSetup') { Invoke-AconPython -Parameters @('qa_prepare.py'); return }
    if ($Mode -eq 'WikiServer') { Invoke-AconPython -Parameters @('wiki_server.py'); return }
    if ($Mode -eq 'Test') {
        Invoke-AconPython -Parameters @('-m','unittest','-v','test_suite')
        Invoke-AconPython -Parameters @('test_student.py')
        return
    }
    if ($Mode -eq 'Doctor') { Invoke-AconPython -Parameters @('suite_setup.py','--doctor'); return }
    $opts = @('suite.py','--mode',$Mode.ToLowerInvariant(),'--stage',$Stage.ToLowerInvariant(),'--workers',"$Workers",
        '--bench',$Bench.ToLowerInvariant(),'--profile',$Profile,'--run-id',$RunId,
        '--arm',$Arm.ToLowerInvariant(),'--train-count',"$TrainCount",
        '--model',$Model,'--optimizer',$Optimizer,'--alternative',$Alternative,
        '--student',$Student.ToLowerInvariant(),'--role',$Role.ToLowerInvariant(),
        '--max-calls',"$MaxCalls",'--limit',"$Limit",'--candidates',"$Candidates",
        '--cost-weight',$CostWeight.ToString([Globalization.CultureInfo]::InvariantCulture))
    if ($SpendPlan) { $opts += '--spend-plan' }
    Invoke-AconPython -Parameters $opts
}
finally { Pop-Location }
