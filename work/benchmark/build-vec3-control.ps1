param([ValidateSet('sse2','avx2')][string] $Isa = 'sse2')

$ErrorActionPreference = 'Stop'
$Work = Split-Path -Parent $PSScriptRoot
$Build = Join-Path $Work "vec3-build\$Isa"
$Data = Join-Path $Work 'vec3-data'
$env:TEMP = $Build
$env:TMP = $Build
$env:VSCMD_SKIP_SENDTELEMETRY = '1'
$env:PATH = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer;' + $env:PATH
$Vs = 'C:\Program Files\Microsoft Visual Studio\18\Community'
& (Join-Path $Vs 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$Config = Get-Content -Raw (Join-Path $Build 'build-config.json') | ConvertFrom-Json
$Flags = Get-Content (Join-Path $Build 'flags.txt')
$Obj = Join-Path $Build 'call-control.obj'
& $Config.compiler @Flags /c "$PSScriptRoot\vec3-call-control.cpp" "/Fo$Obj"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $Config.objdump -d -r --no-show-raw-insn --x86-asm-syntax=intel $Obj |
    Set-Content -Encoding utf8 -LiteralPath (Join-Path $Data "$Isa-call-control.asm")
exit $LASTEXITCODE
