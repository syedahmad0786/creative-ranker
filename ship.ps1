$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
git init -b main 2>$null
git config core.longpaths true

$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
Write-Host "`n=== VERIFY (real run on your machine) ==="
python verify.py
if ($LASTEXITCODE -ne 0) { Write-Host "VERIFY FAILED - not shipping."; exit 1 }

gh repo create syedahmad0786/creative-ranker --public --description "Rank ad copy before you spend: interpretable text features + transparent logistic trained on your creative history - conversion focus (1905.09931 lineage), named drivers per variant, planted-winner/loser verify gates." 2>&1 | Select-Object -Last 1
git remote remove origin 2>$null
git remote add origin https://github.com/syedahmad0786/creative-ranker.git
git add -A
git -c user.name="Ahmad Bukhari" -c user.email="ahmadbukhari4245@gmail.com" commit -m "ship: creative-ranker v1 - verified ad-copy conversion ranker" 2>&1 | Select-Object -Last 1
git push -u origin main 2>&1 | Select-Object -Last 1
Write-Host "`ncreative-ranker shipped -> https://github.com/syedahmad0786/creative-ranker"
