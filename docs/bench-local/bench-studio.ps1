# Same protocol as docs/BENCHMARK-v0.2.2.md (CPU modes), so machines can be compared side by side.
# Usage: .\bench-studio.ps1 -Exe <v0.2.2 exe> -ModelHome <dir with models> -Out <dir> [-Runs 3]
param(
  [Parameter(Mandatory)][string]$Exe,
  [Parameter(Mandatory)][string]$ModelHome,
  [Parameter(Mandatory)][string]$Out,
  [int]$Runs = 3,
  [string]$Only = '.',   # regex on the mode id, e.g. 'enhanced'
  [int]$PauseSec = 2
)
$ErrorActionPreference = 'Stop'
$inv = [Globalization.CultureInfo]::InvariantCulture
New-Item -ItemType Directory -Force "$Out\short", "$Out\long", "$Out\tmp" | Out-Null

function Invoke-Measured([string]$Arguments, [bool]$Pin) {
  $psi = New-Object Diagnostics.ProcessStartInfo
  $psi.FileName = $Exe; $psi.Arguments = $Arguments
  $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
  $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
  $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
  $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
  # The child inherits our affinity, so it is already pinned when it sizes its thread pools.
  $me = [Diagnostics.Process]::GetCurrentProcess(); $full = $me.ProcessorAffinity
  try {
    if ($Pin) { $me.ProcessorAffinity = [IntPtr]1 }
    $p = [Diagnostics.Process]::Start($psi)
  } finally { $me.ProcessorAffinity = $full }
  $so = $p.StandardOutput.ReadToEndAsync(); $se = $p.StandardError.ReadToEndAsync()
  $peak = 0
  while (-not $p.WaitForExit(30)) {
    try { $p.Refresh(); $peak = [Math]::Max($peak, $p.PeakWorkingSet64) } catch {}
  }
  $p.WaitForExit()
  [pscustomobject]@{ Code = $p.ExitCode; Text = $so.Result + "`n" + $se.Result; PeakMB = $peak / 1MB }
}

function Get-Num([string]$Text, [string]$Pattern) {
  $m = [regex]::Match($Text, $Pattern)
  if ($m.Success) { [double]::Parse($m.Groups[1].Value, $inv) } else { $null }
}

$modes = @(
  @{ Id = '05_candle_cpu_q8';   Args = '--model q8 -v hai_dang' },
  @{ Id = '06_candle_cpu_base'; Args = '--model base --backend candle -v hai_dang' },
  @{ Id = '07_onnx_cpu_base';   Args = '--model base --backend onnx -v hai_dang' },
  @{ Id = '08_onnx_cpu_enhanced'; Args = '--model enhanced --backend onnx -v hai_dang'
     Need = 'models\vienue-v3-turbo-enhanced\onnx_update\vieneu_prefill.onnx' },
  @{ Id = '09_nano_cpu_24k';    Args = '--model nano --steps 8 -v minh_quan' },
  @{ Id = '12_candle_cpu_enhanced'; Args = '--model enhanced --backend candle -v hai_dang'
     Need = 'models\vienue-v3-turbo-enhanced\update\model.safetensors' }
) | Where-Object { $_.Id -match $Only -and (-not $_.Need -or (Test-Path (Join-Path $ModelHome $_.Need))) }

$jobs = @()
foreach ($text in 'short', 'long') {
  for ($r = 1; $r -le $Runs; $r++) {
    foreach ($m in $modes) {
      foreach ($cmd in 'speak', 'stream') {
        $jobs += @{ Cmd = $cmd; Text = $text; Run = $r; Id = $m.Id; Args = $m.Args; Cpu = 'full' }
      }
    }
  }
}
for ($r = 1; $r -le $Runs; $r++) {
  foreach ($m in $modes | Where-Object { $_.Id -match '^0[56]_' }) {
    $jobs += @{ Cmd = 'speak'; Text = 'short'; Run = $r; Id = $m.Id; Args = $m.Args + ' --threads 4'; Cpu = 'threads4' }
    $jobs += @{ Cmd = 'speak'; Text = 'short'; Run = $r; Id = $m.Id; Args = $m.Args; Cpu = 'pin1' }
  }
}

$rows = @(); $n = 0
foreach ($j in $jobs) {
  $n++
  $wav = if ($j.Cmd -eq 'speak' -and $j.Cpu -eq 'full') { "$Out\$($j.Text)\$($j.Id).wav" } else { "$Out\tmp\x.wav" }
  $a = '{0} --home "{1}" --cpu {2} --seed 42 -f "{3}" -o "{4}"' -f $j.Cmd, $ModelHome, $j.Args,
    (Join-Path $PSScriptRoot "studio-$($j.Text).txt"), $wav
  $x = Invoke-Measured $a ($j.Cpu -eq 'pin1')
  $row = [pscustomobject]@{
    mode = $j.Id; text = $j.Text; cmd = $j.Cmd; cpu = $j.Cpu; run = $j.Run; exit = $x.Code
    audio_s = Get-Num $x.Text '([\d.]+)s audio'; load_ms = Get-Num $x.Text 'load=(\d+) ms'
    synth_ms = Get-Num $x.Text '(?:synth|total)=(\d+) ms'; first_ms = Get-Num $x.Text 'first_audio=(\d+) ms'
    chunks = Get-Num $x.Text '\((\d+) chunks\)'; rtf = Get-Num $x.Text 'RTF=([\d.]+)'
    peak_mb = [Math]::Round($x.PeakMB, 1)
  }
  $rows += $row
  $rows | Export-Csv "$Out\raw.csv" -NoTypeInformation -Encoding UTF8
  Write-Output ('[{0}/{1}] {2}' -f $n, $jobs.Count, (($row.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' '))
  if ($x.Code -ne 0 -or $null -eq $row.synth_ms) { Write-Output $x.Text.Trim() }
  Start-Sleep -Seconds $PauseSec
}
Remove-Item "$Out\tmp" -Recurse -Force -Confirm:$false
