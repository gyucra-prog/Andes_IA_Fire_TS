param([string]$Root="D:\IA_SI",[string]$WildfireZip="",[switch]$Cleanup)
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot\..
python -m pip install -r requirements-datasets.txt huggingface_hub pyarrow
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
$arguments=@("scripts/local_dataset.py","--root",$Root)
if ($WildfireZip) { $arguments+=@("--wildfire-zip",$WildfireZip) }
if ($Cleanup) { $arguments+="--cleanup" }
python @arguments
if ($LASTEXITCODE -ne 0) { throw "Dataset preparation failed" }
