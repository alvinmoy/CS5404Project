$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\src"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"

& $py fetch.py
& $py run_continual.py --methods entropy,tent,periodic,bn_adapt
& $py run_standard.py
& $py make_figures.py
