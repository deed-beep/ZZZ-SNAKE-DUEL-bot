<#
.SYNOPSIS
    把已经生成好的「蛇对蛇助手 v1.1.0」交付目录重算校验清单并压成 Release 附件。

.DESCRIPTION
    1.1.0 的交付目录由 源码/release.py 生成（它会复制 dist/SnakeAssistant110、
    源码、验收记录、驱动与文档）：

        python 源码/release.py D:\发布\蛇对蛇助手v1.1.0

    本脚本只做最后两步：按目录内容重算 文件校验.json，再用 tar 打包成 zip，
    zip 顶层保留交付目录名。发布前请先确认 exe 能启动、--notice-check 返回 0。

.PARAMETER PackageDir
    交付目录（例如 D:\发布\蛇对蛇助手v1.1.0）。

.PARAMETER Output
    zip 输出路径，默认放在交付目录同级：<PackageDir>.zip。

.EXAMPLE
    .\tools\make_release.ps1 -PackageDir "D:\发布\蛇对蛇助手v1.1.0"

.EXAMPLE
    .\tools\make_release.ps1 -PackageDir "D:\发布\蛇对蛇助手v1.1.0" -Output "D:\发布\蛇对蛇助手v1.1.0.zip"
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$PackageDir,
    [string]$Output,
    [string]$Version = "1.1.0"
)

$ErrorActionPreference = "Stop"

$package = (Resolve-Path -LiteralPath $PackageDir).Path
$packageName = Split-Path -Leaf $package
$parent = Split-Path -Parent $package
$zipPath = if ($Output) { $Output } else { Join-Path $parent ("{0}.zip" -f $packageName) }

# ---- 必需项：缺一个用户就打不开 ----
foreach ($required in @("SnakeAssistant110.exe", "_internal", "使用声明与免责声明.txt")) {
    if (-not (Test-Path -LiteralPath (Join-Path $package $required))) {
        throw "交付目录缺少必需项：$required"
    }
}
if (-not (Test-Path -LiteralPath (Join-Path $package "_internal\app_assets\notice_manifest.sig"))) {
    throw "交付目录缺少签名文件：_internal/app_assets/notice_manifest.sig"
}

Write-Host "交付目录：$package"
Write-Host "输出：    $zipPath"

# ---- 重算校验清单（排除清单自身） ----
$hashes = [ordered]@{}
$files = Get-ChildItem -LiteralPath $package -Recurse -File -Force | Sort-Object { $_.FullName }
foreach ($file in $files) {
    $relative = $file.FullName.Substring($package.Length + 1).Replace("\", "/")
    if ($relative -eq "文件校验.json") { continue }
    $hashes[$relative] = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
}
$json = $hashes | ConvertTo-Json -Depth 3
[System.IO.File]::WriteAllText((Join-Path $package "文件校验.json"), $json, (New-Object System.Text.UTF8Encoding($false)))

# ---- 打包：顶层保留交付目录名 ----
if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath -Force }
$zipDir = Split-Path -Parent $zipPath
if ($zipDir -and -not (Test-Path -LiteralPath $zipDir)) { New-Item -ItemType Directory -Path $zipDir -Force | Out-Null }
& tar -a -c -f $zipPath -C $parent $packageName
if ($LASTEXITCODE -ne 0) { throw "tar 打包失败，退出码 $LASTEXITCODE" }

# ---- 结果 ----
$sizeMb = [math]::Round((Get-Item -LiteralPath $zipPath).Length / 1MB, 1)
$fileCount = (Get-ChildItem -LiteralPath $package -Recurse -File -Force).Count
Write-Host ""
Write-Host "完成：$zipPath" -ForegroundColor Green
Write-Host ("版本 {0}｜包内文件 {1} 个｜校验项 {2} 条｜zip 大小 {3} MB" -f $Version, $fileCount, $hashes.Count, $sizeMb)
