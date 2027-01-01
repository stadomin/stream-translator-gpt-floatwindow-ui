<#
Updates a local CPU install from the latest "-self.N" release of your own fork.

Setup: copy config.example.json to config.local.json (git-ignored) and edit the
paths. Then double-click update-app.bat, or run update-app.ps1.

Only the program files are replaced. config.yaml, models, addons, output, ffmpeg
and everything else in the install folder stay. The old program files are moved
to backup_dir, and are put back if the new version does not pass its start check.

  -CheckOnly     only report whether a newer release exists
  -Force         install the release even if it is already installed
  -Start         start the app afterwards
  -ShortcutOnly  only create or refresh the Start menu shortcut
#>
param(
    [switch]$CheckOnly,
    [switch]$Force,
    [switch]$Start,
    [switch]$ShortcutOnly,
    [string]$ConfigPath = (Join-Path $PSScriptRoot 'config.local.json'),
    [string]$ReleaseApi = ''
)

$ErrorActionPreference = 'Stop'
$assetName = 'StreamTranslator-CPU-App-Update.zip'
$exeName = 'Stream Translator.exe'
# Same list as ALLOWED_UPDATE_NAMES in app/backend/core/app_update_manager.py.
$programItems = @(
    'app-update-build.json', 'StreamTranslatorUpdater.exe', 'PORTABLE_GUIDE_zh-TW.txt', $exeName,
    'UPDATE_NOTES_zh-TW.txt', '_internal', '_js_runtime', '_runtime'
)

function Read-Json([string]$Path) { [IO.File]::ReadAllText($Path) | ConvertFrom-Json }

function New-Client {
    $client = New-Object Net.WebClient
    $client.Encoding = [Text.Encoding]::UTF8
    $client.Headers['User-Agent'] = 'StreamTranslator-Local-Update'
    return $client
}

function Set-StartMenuShortcut {
    if (-not $config.start_menu_shortcut) { return }
    $path = Join-Path ([Environment]::GetFolderPath('Programs')) "$($config.start_menu_shortcut).lnk"
    $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
    $shortcut.TargetPath = Join-Path $installDir $exeName
    $shortcut.WorkingDirectory = $installDir
    $shortcut.Save()
    Write-Host "開始功能表捷徑：$($config.start_menu_shortcut)"
}

function Restore-Backup {
    foreach ($name in $installed) { Remove-Item -LiteralPath (Join-Path $installDir $name) -Recurse -Force }
    foreach ($name in $movedOut) { Move-Item -LiteralPath (Join-Path $backup $name) -Destination $installDir }
}

if (-not (Test-Path -LiteralPath $ConfigPath)) {
    throw "找不到 $ConfigPath。請複製 config.example.json 成 config.local.json，再改成你電腦上的路徑。"
}
$config = Read-Json $ConfigPath
foreach ($key in 'repository', 'install_dir', 'backup_dir') {
    if (-not $config.$key) { throw "設定檔缺少 $key" }
}
$installDir = [IO.Path]::GetFullPath($config.install_dir).TrimEnd('\')
$backupRoot = [IO.Path]::GetFullPath($config.backup_dir).TrimEnd('\')
if (-not (Test-Path -LiteralPath (Join-Path $installDir $exeName))) { throw "install_dir 裡沒有 ${exeName}：$installDir" }
if ([IO.Path]::GetPathRoot($installDir) -ne [IO.Path]::GetPathRoot($backupRoot)) { throw 'backup_dir 必須和 install_dir 在同一個磁碟' }
if ("$backupRoot\".StartsWith("$installDir\", [StringComparison]::OrdinalIgnoreCase)) { throw 'backup_dir 不能放在 install_dir 裡面' }

if ($ShortcutOnly) { Set-StartMenuShortcut; return }

# --- Find the latest release -------------------------------------------------
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
if (-not $ReleaseApi) { $ReleaseApi = "https://api.github.com/repos/$($config.repository)/releases/latest" }
try { $release = (New-Client).DownloadString($ReleaseApi) | ConvertFrom-Json }
catch { throw "讀不到 $($config.repository) 的最新 Release（可能還沒有發佈過）：$($_.Exception.Message)" }
$tag = [string]$release.tag_name
$asset = @($release.assets | Where-Object name -eq $assetName)[0]
if (-not $asset) { throw "Release $tag 沒有 $assetName" }
if ($asset.digest -notmatch '^sha256:([0-9a-fA-F]{64})$') { throw "Release $tag 沒有提供 SHA256，無法驗證下載檔" }
$expectedHash = $Matches[1]

$statePath = Join-Path $installDir 'self-release.json'
$current = if (Test-Path -LiteralPath $statePath) { (Read-Json $statePath).tag } else { '(不是從 Release 安裝)' }
Write-Host "目前版本：$current"
Write-Host "最新版本：$tag"
if ($current -eq $tag -and -not $Force) { Write-Host '已經是最新版。'; return }
if ($CheckOnly) { Write-Host '有新版可以更新。'; return }

function Assert-NotRunning {
    $running = @(Get-Process | Where-Object { $_.Path -and $_.Path.StartsWith("$installDir\", [StringComparison]::OrdinalIgnoreCase) })
    if ($running) { throw "請先關閉 Stream Translator 再更新（還在執行：$(($running.ProcessName | Sort-Object -Unique) -join '、')）" }
}
Assert-NotRunning

# --- Download, verify, unpack ------------------------------------------------
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$staging = Join-Path $backupRoot ".staging-$stamp"
$backup = Join-Path $backupRoot "self-update-$stamp"
New-Item -ItemType Directory -Path "$staging\new" -Force | Out-Null
try {
    Write-Host ("下載 {0}（{1:N0} MB）..." -f $assetName, ($asset.size / 1MB))
    $zip = Join-Path $staging $assetName
    (New-Client).DownloadFile($asset.browser_download_url, $zip)
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expectedHash) { throw '下載檔的 SHA256 不符，已停止更新' }

    Write-Host '解壓縮...'
    & "$env:SystemRoot\System32\tar.exe" -xf $zip -C "$staging\new"
    if ($LASTEXITCODE -ne 0) { throw "解壓縮失敗（$LASTEXITCODE）" }
    $newItems = @(Get-ChildItem -LiteralPath "$staging\new" -Force)
    $unexpected = @($newItems | Where-Object { $_.Name -notin $programItems })
    if ($unexpected) { throw "更新包有不該出現的項目：$($unexpected.Name -join '、')" }
    foreach ($name in $exeName, '_internal', '_runtime', 'app-update-build.json') {
        if ($name -notin $newItems.Name) { throw "更新包缺少 $name" }
    }
    if ((Read-Json "$staging\new\app-update-build.json").profile -ne 'cpu') { throw '更新包不是 CPU 版' }

    # --- Swap program files --------------------------------------------------
    Assert-NotRunning
    New-Item -ItemType Directory -Path $backup -Force | Out-Null
    $configYaml = Join-Path $installDir 'config.yaml'
    if (Test-Path -LiteralPath $configYaml) { Copy-Item -LiteralPath $configYaml -Destination $backup }
    if (Test-Path -LiteralPath $statePath) { Copy-Item -LiteralPath $statePath -Destination $backup }
    $movedOut = New-Object Collections.Generic.List[string]
    $installed = New-Object Collections.Generic.List[string]
    try {
        Write-Host '替換程式檔...'
        foreach ($item in $newItems) {
            $target = Join-Path $installDir $item.Name
            if (Test-Path -LiteralPath $target) {
                Move-Item -LiteralPath $target -Destination $backup
                $movedOut.Add($item.Name)
            }
            Move-Item -LiteralPath $item.FullName -Destination $installDir
            $installed.Add($item.Name)
        }
        Write-Host '檢查新版能否啟動...'
        $check = Start-Process -FilePath (Join-Path $installDir $exeName) -ArgumentList '--update-health-check' -WorkingDirectory $installDir -WindowStyle Hidden -PassThru
        $null = $check.Handle  # keeps ExitCode readable in Windows PowerShell
        if (-not $check.WaitForExit(120000)) {
            $check.Kill()
            $check.WaitForExit()
            throw '新版啟動檢查逾時'
        }
        if ($check.ExitCode -ne 0) { throw "新版啟動檢查失敗（$($check.ExitCode)）" }
    } catch {
        $reason = $_.Exception.Message
        Write-Warning "更新失敗，還原舊版：$reason"
        try { Restore-Backup }
        catch { throw "還原沒有完成：$($_.Exception.Message)。舊版程式檔在 $backup，請手動移回 $installDir" }
        # Nothing useful is left in it, and it must not count as a backup below.
        Remove-Item -LiteralPath $backup -Recurse -Force
        throw "更新失敗，已還原成舊版：$reason"
    }
} finally {
    Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
}

$state = [ordered]@{ tag = $tag; installed_at = (Get-Date).ToString('o') } | ConvertTo-Json
[IO.File]::WriteAllText($statePath, $state)
Set-StartMenuShortcut

# Only remove backups this script made.
$keep = if ($null -ne $config.keep_backups) { [Math]::Max(1, [int]$config.keep_backups) } else { 2 }
Get-ChildItem -LiteralPath $backupRoot -Directory |
    Where-Object Name -match '^self-update-\d{8}-\d{6}$' |
    Sort-Object Name -Descending | Select-Object -Skip $keep |
    Remove-Item -Recurse -Force

Write-Host "已更新到 $tag。舊版備份：$backup" -ForegroundColor Green
if ($Start) { Start-Process -FilePath (Join-Path $installDir $exeName) -WorkingDirectory $installDir }
