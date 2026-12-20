# Local A/B benchmark for the Windows release builds (CPU). Windows PowerShell 5.1+, no Python needed.
# Usage: .\bench.ps1 -Old <v0.2.1 exe> -New <v0.2.2 exe> -ModelHome <dir with models> -Out <dir> [-Runs 3]
param(
  [Parameter(Mandatory)][string]$Old,
  [Parameter(Mandatory)][string]$New,
  [Parameter(Mandatory)][string]$ModelHome,
  [Parameter(Mandatory)][string]$Out,
  [int]$Runs = 3,
  [int]$PauseSec = 2
)
$ErrorActionPreference = 'Stop'
$inv = [Globalization.CultureInfo]::InvariantCulture
New-Item -ItemType Directory -Force $Out | Out-Null

function Invoke-Measured([string]$Exe, [string]$Arguments) {
  $psi = New-Object Diagnostics.ProcessStartInfo
  $psi.FileName = $Exe; $psi.Arguments = $Arguments
  $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
  $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
  $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
  $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $p = [Diagnostics.Process]::Start($psi)
  $so = $p.StandardOutput.ReadToEndAsync(); $se = $p.StandardError.ReadToEndAsync()
  $peak = 0
  while (-not $p.WaitForExit(30)) {
    try { $p.Refresh(); $peak = [Math]::Max($peak, $p.PeakWorkingSet64) } catch {}
  }
  $p.WaitForExit(); $wall = $sw.Elapsed.TotalSeconds
  [pscustomobject]@{ Code = $p.ExitCode; Text = $so.Result + "`n" + $se.Result
    PeakMB = $peak / 1MB; Wall = $wall; Cpu = $p.TotalProcessorTime.TotalSeconds }
}

function Get-Num([string]$Text, [string]$Pattern) {
  $m = [regex]::Match($Text, $Pattern)
  if ($m.Success) { [double]::Parse($m.Groups[1].Value, $inv) } else { $null }
}

$modes = @(
  @{ Id = 'base'; Args = '--model base --backend candle -v hai_dang' },
  @{ Id = 'q8';   Args = '--model q8 -v hai_dang' },
  @{ Id = 'onnx'; Args = '--model base --backend onnx -v hai_dang' },
  @{ Id = 'nano'; Args = '--model nano -v minh_quan' }
)
$jobs = @()
foreach ($cmd in 'speak', 'stream') {
  foreach ($text in 'ngan', 'dai') {
    for ($r = 1; $r -le $Runs; $r++) {
      foreach ($m in $modes) {
        foreach ($b in @(@('old', $Old), @('new', $New))) {
          $jobs += @{ Cmd = $cmd; Text = $text; Run = $r; Mode = $m; Build = $b[0]; Exe = $b[1] }
        }
      }
    }
  }
}
$csv = Join-Path $Out 'raw.csv'
$rows = @(); $n = 0
foreach ($j in $jobs) {
  $n++
  $id = '{0}_{1}_{2}_{3}' -f $j.Cmd, $j.Text, $j.Build, $j.Mode.Id
  $a = '{0} --home "{1}" --cpu {2} --seed 7 -f "{3}" -o "{4}"' -f $j.Cmd, $ModelHome, $j.Mode.Args,
    (Join-Path $PSScriptRoot "$($j.Text).txt"), (Join-Path $Out "$id.wav")
  $x = Invoke-Measured $j.Exe $a
  $audio = Get-Num $x.Text '([\d.]+)s audio'
  $synth = Get-Num $x.Text '(?:synth|total)=(\d+) ms'
  $row = [pscustomobject]@{
    cmd = $j.Cmd; text = $j.Text; mode = $j.Mode.Id; build = $j.Build; run = $j.Run; exit = $x.Code
    audio_s = $audio; load_ms = Get-Num $x.Text 'load=(\d+) ms'; synth_ms = $synth
    first_ms = Get-Num $x.Text 'first_audio=(\d+) ms'; rtf = Get-Num $x.Text 'RTF=([\d.]+)'
    peak_mb = [Math]::Round($x.PeakMB, 1); wall_s = [Math]::Round($x.Wall, 3); cpu_s = [Math]::Round($x.Cpu, 3)
  }
  $rows += $row
  $rows | Export-Csv $csv -NoTypeInformation -Encoding UTF8
  Write-Output ('[{0}/{1}] {2} run{3} exit={4} audio={5} load={6} synth={7} first={8} rtf={9} peak={10}' -f $n,
    $jobs.Count, $id, $j.Run, $x.Code, $audio, $row.load_ms, $synth, $row.first_ms, $row.rtf, $row.peak_mb)
  if ($x.Code -ne 0 -or $null -eq $synth) { Write-Output $x.Text.Trim() }
  Start-Sleep -Seconds $PauseSec
}
