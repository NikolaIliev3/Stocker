# Installs and starts Stocker on Windows the way a person would, then checks what happened.
param([string]$Root)
$ErrorActionPreference = 'Stop'
$trial = Join-Path (Get-Location) 'trial'
New-Item -ItemType Directory -Force $trial | Out-Null
$env:STOCKER_HOME = "$env:USERPROFILE\Потребител\.stocker"
New-Item -ItemType Directory -Force $env:STOCKER_HOME | Out-Null
'{"holdings":[{"symbol":"KO","quantity":3,"buy_price":60,"buy_date":"2025-03-04","notes":"бележка"}]}' |
  Out-File -Encoding utf8 "$env:STOCKER_HOME\holdings.json"

function Fail($text) { Get-Content "$env:STOCKER_HOME\stocker.log" -ErrorAction SilentlyContinue; throw $text }

& cmd /c "`"$Root\Stocker.bat`" --prepare-only"
if ($LASTEXITCODE) { Fail "Stocker.bat failed with $LASTEXITCODE" }
$link = "$([Environment]::GetFolderPath('Desktop'))\Stocker.lnk"
if (-not (Test-Path $link)) { Fail 'No shortcut on the desktop' }

function Address {
  for ($i = 0; $i -lt 60; $i++) {
    if (Test-Path "$env:STOCKER_HOME\running.json") {
      return (Get-Content "$env:STOCKER_HOME\running.json" -Raw | ConvertFrom-Json).address
    }
    Start-Sleep 1
  }
  Fail 'Stocker did not start'
}

Invoke-Item $link   # A double click on the shortcut.
$address = Address
$session = New-Object Microsoft.PowerShell.Commands.WebRequestSession
$page = Invoke-WebRequest $address -WebSession $session -UseBasicParsing
$base = $address.Substring(0, $address.IndexOf('?'))
$settings = (Invoke-WebRequest "${base}api/settings" -WebSession $session -UseBasicParsing).Content | ConvertFrom-Json
if ($settings.moved.holdings -ne 1) { Fail 'The old holding did not arrive' }
if ($settings.move_problem) { Fail $settings.move_problem }
Start-Sleep 25
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$area = [System.Windows.Forms.SystemInformation]::VirtualScreen
$picture = New-Object System.Drawing.Bitmap $area.Width, $area.Height
[System.Drawing.Graphics]::FromImage($picture).CopyFromScreen($area.Location, [System.Drawing.Point]::Empty, $area.Size)
$picture.Save("$trial\window.png")
Copy-Item "$env:STOCKER_HOME\stocker.log" $trial
$mine = Get-Process pythonw -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -eq 'Stocker' }
"Own window: $([bool]$mine)"
Get-Content "$env:STOCKER_HOME\stocker.log"
if ($mine) {
  $mine | ForEach-Object { $_.CloseMainWindow() | Out-Null }
  Start-Sleep 6
  if (Test-Path "$env:STOCKER_HOME\running.json") { Fail 'Stocker kept running after its window was closed' }
} else { Fail 'Stocker opened without a window of its own' }
'Everything worked.'
