# kotonami を Windows の日本語入力として組み立てるのに要る道具が、この PC にそろっているかを調べる。
# 読むだけで、何も入れない・設定を変えない・外へつながない（ファイルとレジストリを読み、入っている道具に版を尋ねるだけ）。
#
#   使い方（リポジトリのフォルダで）：
#     powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check_windows.ps1
#     powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check_windows.ps1 -Out check.txt   # 結果をファイルにも書く
#   -ExecutionPolicy Bypass は、この 1 回の実行だけに効く（PC の実行ポリシーは変えない）。
#   出力の中の自分のフォルダ（C:\Users\<名前>）は %USERPROFILE% に書き換えて出す。
#
# 気をつけていること：
#   - wsl.exe は動かさない（入っていない PC では、入れるかを聞いてくることがある）。入っているかは、アプリの一覧とレジストリで見る。
#   - python.exe がストアへの入口（WindowsApps の中）なら動かさない（動かすとストアが開く）。
#   - rustup には RUSTUP_AUTO_INSTALL=0 をこの実行の中だけで付ける（足りない道具を勝手に取ってこないように）。
# このファイルは BOM つきの UTF-8 で保存する（Windows PowerShell 5.1 は BOM のない UTF-8 を読み違える）。
[CmdletBinding()]
param([string]$Out)

$ErrorActionPreference = 'Continue'
$script:lines = New-Object System.Collections.Generic.List[string]
$script:missing = New-Object System.Collections.Generic.List[string]
$oldOutEnc = [Console]::OutputEncoding
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$env:RUSTUP_AUTO_INSTALL = '0'

function Mask([string]$s) {
  if ($null -eq $s) { return '' }
  if ($env:USERPROFILE) { $s = $s -replace [regex]::Escape($env:USERPROFILE), '%USERPROFILE%' }
  return $s
}
function Say([string]$s) { $m = Mask $s; $script:lines.Add($m); Write-Host $m }
function Head([string]$s) { Say ''; Say "== $s" }
function Mark([string]$name, [bool]$ok, [string]$detail) {
  $mark = if ($ok) { '[あり]' } else { '[なし]' }
  if ($detail) { Say "  $mark $name：$detail" } else { Say "  $mark $name" }
}
function Need([string]$s) { $script:missing.Add($s) }
function Run([string]$exe, [string[]]$argv) {
  try {
    $o = & $exe @argv 2>&1 | ForEach-Object { "$_" }
    return ($o -join "`n").Trim()
  } catch { return $null }
}
function FindExe([string]$name) { Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 }
function RegVal([string]$path, [string]$name) {
  try { (Get-ItemProperty -LiteralPath $path -Name $name -ErrorAction Stop).$name } catch { $null }
}

Say 'kotonami：Windows で組み立てる道具の確かめ（読むだけ）'
Say ("調べた日時：" + (Get-Date -Format 'yyyy-MM-dd HH:mm'))

# ---- Windows と PC ----
Head 'Windows と PC'
$os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
$cv = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
if ($os) {
  Say ("  " + $os.Caption + "（" + (RegVal $cv 'DisplayVersion') + "、ビルド " + $os.BuildNumber + "." + (RegVal $cv 'UBR') + "、" + $os.OSArchitecture + "）")
  Say ("  メモリ：合計 {0:N1} GB・いま空き {1:N1} GB" -f ($os.TotalVisibleMemorySize / 1MB), ($os.FreePhysicalMemory / 1MB))
}
$cpu = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
if ($cpu) { Say ("  CPU：" + $cpu.Name.Trim() + "（論理プロセッサ " + $cpu.NumberOfLogicalProcessors + "）") }
$drives = @()
$here = (Get-Location).Path
foreach ($p in @($here, $env:LOCALAPPDATA, $env:USERPROFILE)) { if ($p) { $drives += $p.Substring(0, 1) } }
foreach ($d in ($drives | Select-Object -Unique)) {
  $pd = Get-PSDrive -Name $d -ErrorAction SilentlyContinue
  if ($pd) { Say ("  ディスク {0}:：空き {1:N1} GB" -f $d, ($pd.Free / 1GB)) }
}
Say ("  いまのフォルダ：" + $here)
$sac = RegVal 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy' 'VerifiedAndReputablePolicyState'
$sacText = switch ($sac) { 0 { 'オフ' } 1 { 'オン（署名のない自作の DLL・exe が止められることがある）' } 2 { '評価中（オンになることがある）' } default { '分からない' } }
Say ("  スマート アプリ コントロール：" + $sacText)

# ---- Rust ----
Head 'Rust（rustup・cargo）'
$rustup = FindExe 'rustup'
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
$rustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $env:USERPROFILE '.rustup' }
if (-not $rustup -and (Test-Path (Join-Path $cargoHome 'bin\rustup.exe'))) {
  Say ("  rustup はあるが PATH に入っていない：" + (Join-Path $cargoHome 'bin'))
  $rustup = Get-Item (Join-Path $cargoHome 'bin\rustup.exe')
}
if ($rustup) {
  $rp = if ($rustup.Source) { $rustup.Source } else { $rustup.FullName }
  Mark 'rustup' $true ((Run $rp @('--version')) -split "`n" | Select-Object -First 1)
  Say '  入っている toolchain：'
  foreach ($l in ((Run $rp @('toolchain', 'list')) -split "`n")) { if ($l) { Say "    $l" } }
  $tcDir = Join-Path $rustupHome 'toolchains'
  $hasMsvc64 = $false; $hasMsvc32 = $false
  if (Test-Path $tcDir) {
    foreach ($tc in Get-ChildItem $tcDir -Directory) {
      $rl = Join-Path $tc.FullName 'lib\rustlib'
      if (Test-Path $rl) {
        $targets = Get-ChildItem $rl -Directory | Where-Object { $_.Name -like '*-*-*' } | ForEach-Object { $_.Name }
        Say ("    " + $tc.Name + " の target：" + ($targets -join '、'))
        if ($targets -contains 'x86_64-pc-windows-msvc') { $hasMsvc64 = $true }
        if ($targets -contains 'i686-pc-windows-msvc') { $hasMsvc32 = $true }
      }
    }
  }
  Mark 'x86_64-pc-windows-msvc（64 ビットのアプリ用・変換の本体）' $hasMsvc64 ''
  Mark 'i686-pc-windows-msvc（32 ビットのアプリ用の DLL。あとで）' $hasMsvc32 ''
  if (-not $hasMsvc64) { Need 'Rust の target x86_64-pc-windows-msvc' }
} else {
  Mark 'rustup' $false '入っていない（Chromium などに入っている Rust は別物で、ここでは使わない）'
  Need 'Rust（rustup と stable の x86_64-pc-windows-msvc）'
}

# ---- Visual Studio / Build Tools（MSVC） ----
Head 'Visual Studio・Build Tools（MSVC のリンカ）'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$haveLink64 = $false; $haveLink32 = $false
if (Test-Path $vswhere) {
  $json = Run $vswhere @('-all', '-prerelease', '-products', '*', '-format', 'json', '-utf8')
  $vs = @()
  try { $vs = $json | ConvertFrom-Json } catch {}
  if (-not $vs -or $vs.Count -eq 0) { Mark 'Visual Studio・Build Tools' $false '' }
  foreach ($v in $vs) {
    Say ("  " + $v.displayName + "（" + $v.installationVersion + "）：" + $v.installationPath)
    $msvc = Join-Path $v.installationPath 'VC\Tools\MSVC'
    if (Test-Path $msvc) {
      foreach ($t in Get-ChildItem $msvc -Directory) {
        $l64 = Test-Path (Join-Path $t.FullName 'bin\Hostx64\x64\link.exe')
        $l32 = Test-Path (Join-Path $t.FullName 'bin\Hostx64\x86\link.exe')
        $atl = Test-Path (Join-Path $t.FullName 'atlmfc\include\atlbase.h')
        Say ("    MSVC " + $t.Name + "：x64 のリンカ " + $(if ($l64) { 'あり' } else { 'なし' }) + "・x86 のリンカ " + $(if ($l32) { 'あり' } else { 'なし' }) + "・ATL " + $(if ($atl) { 'あり' } else { 'なし' }))
        if ($l64) { $haveLink64 = $true }
        if ($l32) { $haveLink32 = $true }
      }
    } else {
      Say '    C++ の道具（VC\Tools\MSVC）は入っていない'
    }
  }
} else {
  Mark 'Visual Studio Installer（vswhere）' $false '見つからない'
}
Mark 'MSVC の x64 のリンカ（link.exe）' $haveLink64 ''
if (-not $haveLink64) { Need 'MSVC の C++ の道具（x64/x86 のビルド ツール）' }

# ---- Windows SDK ----
Head 'Windows SDK（TSF の定義・Windows のライブラリ）'
$kits = RegVal 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots' 'KitsRoot10'
if (-not $kits) { $kits = RegVal 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows Kits\Installed Roots' 'KitsRoot10' }
$haveSdk = $false
if ($kits -and (Test-Path (Join-Path $kits 'Lib'))) {
  Say ("  置き場所：" + $kits)
  foreach ($v in Get-ChildItem (Join-Path $kits 'Lib') -Directory | Where-Object { $_.Name -like '10.*' }) {
    $k64 = Test-Path (Join-Path $v.FullName 'um\x64\kernel32.lib')
    $k32 = Test-Path (Join-Path $v.FullName 'um\x86\kernel32.lib')
    $ctf = Test-Path (Join-Path $kits ("Include\" + $v.Name + "\um\msctf.h"))
    Say ("    " + $v.Name + "：x64 のライブラリ " + $(if ($k64) { 'あり' } else { 'なし' }) + "・x86 " + $(if ($k32) { 'あり' } else { 'なし' }) + "・msctf.h " + $(if ($ctf) { 'あり' } else { 'なし' }))
    if ($k64) { $haveSdk = $true }
  }
} else {
  Mark 'Windows 10/11 SDK' $false '見つからない'
}
if (-not $haveSdk) { Need 'Windows SDK（x64 のライブラリ）' }

# ---- Git と Git Bash（データを取ってくるスクリプト用） ----
Head 'Git と Git Bash（scripts\*.sh でデータを取ってくる）'
$git = FindExe 'git'
if ($git) { Mark 'git' $true ((Run $git.Source @('--version')) + '：' + $git.Source) } else { Mark 'git' $false 'PATH にない' }
$gitRoot = RegVal 'HKLM:\SOFTWARE\GitForWindows' 'InstallPath'
if (-not $gitRoot -and (Test-Path (Join-Path $env:ProgramFiles 'Git\bin\bash.exe'))) { $gitRoot = Join-Path $env:ProgramFiles 'Git' }
if (-not $gitRoot -and $env:LOCALAPPDATA -and (Test-Path (Join-Path $env:LOCALAPPDATA 'Programs\Git\bin\bash.exe'))) { $gitRoot = Join-Path $env:LOCALAPPDATA 'Programs\Git' }
if ($gitRoot -and (Test-Path (Join-Path $gitRoot 'bin\bash.exe'))) {
  Mark 'Git Bash（Git for Windows）' $true $gitRoot
  $tools = [ordered]@{
    'curl'      = @('mingw64\bin\curl.exe', 'usr\bin\curl.exe')
    'sha256sum' = @('usr\bin\sha256sum.exe')
    'mktemp'    = @('usr\bin\mktemp.exe')
    'unzip'     = @('usr\bin\unzip.exe')
    'bunzip2'   = @('usr\bin\bunzip2.exe', 'usr\bin\bzip2.exe')
    'zip'       = @('usr\bin\zip.exe')
  }
  $use = @{ 'curl' = 'どれも'; 'sha256sum' = 'どれも'; 'mktemp' = 'どれも'; 'unzip' = 'fetch_data.sh・build_base.sh'; 'bunzip2' = 'build_base.sh'; 'zip' = 'build_base.sh・build_web.sh' }
  foreach ($k in $tools.Keys) {
    $found = $false
    foreach ($rel in $tools[$k]) { if (Test-Path (Join-Path $gitRoot $rel)) { $found = $true } }
    Mark ("  " + $k) $found ("使うスクリプト：" + $use[$k])
    if (-not $found -and ($k -eq 'unzip')) { Need 'Git Bash の unzip（fetch_data.sh が使う。なければ取り出し方を変える）' }
  }
} else {
  Mark 'Git Bash（Git for Windows）' $false '見つからない'
  Need 'bash が動く所（Git for Windows の Git Bash か WSL）'
}
if ($git) {
  $crlf = Run $git.Source @('config', '--show-origin', '--get-all', 'core.autocrlf')
  if ($crlf) { Say ("  git の core.autocrlf：" + ($crlf -replace "`t", ' ')) } else { Say '  git の core.autocrlf：設定なし' }
}

# ---- WSL（基礎の記録を作る build_base.sh 用。任意） ----
Head 'WSL（build_base.sh を動かすなら。任意）'
$wslPkg = Get-AppxPackage -Name 'MicrosoftCorporationII.WindowsSubsystemForLinux' -ErrorAction SilentlyContinue
if ($wslPkg) { Mark 'WSL（ストア版）' $true $wslPkg.Version } else { Mark 'WSL（ストア版）' $false '' }
$lxss = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss'
if (Test-Path $lxss) {
  $names = Get-ChildItem $lxss -ErrorAction SilentlyContinue | ForEach-Object { RegVal $_.PSPath 'DistributionName' } | Where-Object { $_ }
  if ($names) { Say ("  入っている Linux：" + ($names -join '、')) } else { Say '  入っている Linux：なし' }
} else {
  Say '  入っている Linux：なし'
}

# ---- Python（build_base.sh・build_web.sh が使う。任意） ----
Head 'Python（build_base.sh・build_web.sh が使う。任意）'
$py = FindExe 'py'
if ($py) { Mark 'py（Python のランチャー）' $true ((Run $py.Source @('-0p')) -replace "`n", '／') } else { Mark 'py（Python のランチャー）' $false '' }
foreach ($n in @('python', 'python3')) {
  $c = FindExe $n
  if (-not $c) { Mark $n $false ''; continue }
  if ($c.Source -like '*\WindowsApps\*') { Mark $n $false ('ストアへの入口だけ（' + $c.Source + '）。動かしていない') }
  else { Mark $n $true ((Run $c.Source @('--version')) + '：' + $c.Source) }
}

# ---- Windows に入っている道具 ----
Head 'Windows に最初から入っている道具'
foreach ($n in @('curl.exe', 'tar.exe', 'certutil.exe')) {
  $p = Join-Path $env:SystemRoot ("System32\" + $n)
  Mark $n (Test-Path $p) ''
}

# ---- いまの日本語入力（元に戻すときの基準） ----
Head 'いまの言語とキーボード（登録したあと、元に戻すときの基準）'
try {
  foreach ($l in Get-WinUserLanguageList) {
    Say ("  " + $l.LanguageTag + "（" + $l.LocalizedName + "）")
    foreach ($t in $l.InputMethodTips) {
      $label = ''
      if ($t -like '*{03B5835F-F03C-411B-9CE2-AA23E1171E36}*') { $label = '（Microsoft IME）' }
      Say ("    " + $t + $label)
    }
  }
  $ov = Get-WinDefaultInputMethodOverride
  if ($ov) { Say ("  既定の入力方法の上書き：" + $ov.InputMethodTip + " " + $ov.Description) } else { Say '  既定の入力方法の上書き：なし' }
} catch {
  Say '  読めなかった'
}

# ---- まとめ ----
Head 'まとめ：足りないもの'
if ($script:missing.Count -eq 0) { Say '  なし（組み立てに要る道具はそろっている）' }
foreach ($m in $script:missing) { Say ("  - " + $m) }
Say ''
Say 'この結果には、自分のフォルダの名前を %USERPROFILE% に書き換えたものを出している。会話に貼る前に中身を見て、出したくない所は消してよい。'

try { [Console]::OutputEncoding = $oldOutEnc } catch {}
if ($Out) {
  $enc = New-Object System.Text.UTF8Encoding($true)
  $outPath = if ([System.IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $here $Out }
  [System.IO.File]::WriteAllLines($outPath, $script:lines, $enc)
  Write-Host ("書いた：" + (Mask $outPath))
}
