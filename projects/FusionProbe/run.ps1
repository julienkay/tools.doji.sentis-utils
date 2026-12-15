# Runs one mode of the fusion probe headless and prints its log lines.
# Usage: ./run.ps1 -Mode crispfull -Api d3d12 [-Variant hand] [-Runs 3] [-Unity <path to Unity.exe>]
# Other options go in environment variables (see README.md). Start the RAM watchdog of the model-perf-run skill
# before a mode that loads a model, and run one Unity instance at a time.
param(
    [string]$Mode = "gen",
    [string]$Api = "d3d12",
    [string]$Variant = "hand",
    [int]$Runs = 3,
    [string]$Unity = ""
)
$project = $PSScriptRoot
$version = (Get-Content "$project\ProjectSettings\ProjectVersion.txt" | Select-String "m_EditorVersion: (.*)").Matches[0].Groups[1].Value
if ($Unity -eq "") { $Unity = $env:UNITY_EDITOR_PATH }
if ($Unity -eq "" -or $null -eq $Unity) { $Unity = "C:\Program Files\Unity\Hub\Editor\$version\Editor\Unity.exe" }
if (-not (Test-Path $Unity)) { throw "No Unity $version at $Unity. Pass -Unity or set UNITY_EDITOR_PATH." }
$logs = Join-Path $project "Logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$ts = Get-Date -Format "yyyyMMdd-HHmmss"
$env:E2E_MODE = $Mode
$env:E2E_VARIANT = $Variant
$env:E2E_RUNS = "$Runs"
if (-not $env:E2E_OUT) { $env:E2E_OUT = Join-Path $logs "out-$Api" }
$log = Join-Path $logs "probe-$Mode-$Variant-$Api-$ts.log"
$argv = @("-batchmode", "-projectPath", "`"$project`"", "-executeMethod", "Doji.AI.Crisp.CensusProbe.E2EProbe.Run",
    "-logFile", "`"$log`"", "-force-$Api", "-burst-force-sync-compilation")
$p = Start-Process -FilePath $Unity -ArgumentList $argv -PassThru
if (-not $p.WaitForExit(2400000)) { Stop-Process -Id $p.Id -Force; "TIMEOUT" }
"exit $($p.ExitCode) log $log"
Select-String -Path $log -Pattern "^E2E |error CS|Exception|887a" | ForEach-Object { $_.Line }
