# One-line install of the native Capablanca GUI on Windows.
#
#   irm https://raw.githubusercontent.com/VLOD-ZDOV/CappyChess0/main/native/install.ps1 | iex
#
# Installs into %LOCALAPPDATA%\Capablanca, adds a Start Menu shortcut, and lets
# the GUI fetch the newest .onnx itself. No Python, no compiler, no admin rights.

$ErrorActionPreference = 'Stop'

$Repo = 'VLOD-ZDOV/CappyChess0'
$Dest = Join-Path $env:LOCALAPPDATA 'Capablanca'

Write-Host 'Ищу последний релиз…' -ForegroundColor Cyan
$release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" `
                             -Headers @{ 'User-Agent' = 'CapablancaInstaller' }
$tag = $release.tag_name
$asset = $release.assets | Where-Object { $_.name -like "*$tag-windows-x64.zip" } |
         Select-Object -First 1
if (-not $asset) {
  throw "В релизе $tag нет сборки для Windows. Скачайте вручную: https://github.com/$Repo/releases"
}

$zip = Join-Path $env:TEMP "capablanca-$tag.zip"
Write-Host "Скачиваю $($asset.name) ($([math]::Round($asset.size/1MB)) МБ)…" -ForegroundColor Cyan
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip

if (Test-Path $Dest) { Remove-Item $Dest -Recurse -Force }
New-Item -ItemType Directory -Path $Dest | Out-Null
Expand-Archive -Path $zip -DestinationPath $Dest -Force
Remove-Item $zip

$exe = Join-Path $Dest 'capablanca-gui.exe'
if (-not (Test-Path $exe)) { throw "в архиве нет capablanca-gui.exe" }

$menu = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut((Join-Path $menu 'Capablanca AI.lnk'))
$link.TargetPath = $exe
$link.WorkingDirectory = $Dest
$link.Description = 'Capablanca AI'
$link.Save()

Write-Host "Готово: $Dest" -ForegroundColor Green
Write-Host 'Запуск: «Capablanca AI» в меню Пуск.'
Write-Host 'Сеть GUI скачает сам: вкладка «Настройки» → «Скачать последнюю с GitHub».'
