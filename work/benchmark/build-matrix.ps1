param([ValidateSet('sse2','avx2')][string] $Isa, [int] $Shard = -1, [int] $Jobs = 8)

$ErrorActionPreference = 'Stop'
$Work = Split-Path -Parent $PSScriptRoot
$Root = Split-Path -Parent $Work
$Vcl = Join-Path (Split-Path -Parent $Root) 'vcl2-xa64'
$Build = Join-Path $Work "matrix-build\$Isa"
New-Item -ItemType Directory -Force -Path $Build | Out-Null
$env:TEMP = $Build
$env:TMP = $Build
$env:VSCMD_SKIP_SENDTELEMETRY = '1'
$env:PATH = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer;' + $env:PATH
$Vs = 'C:\Program Files\Microsoft Visual Studio\18\Community'
& (Join-Path $Vs 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$Compiler = Join-Path $Vs 'VC\Tools\Llvm\x64\bin\clang-cl.exe'
$Objdump = Join-Path $Vs 'VC\Tools\Llvm\x64\bin\llvm-objdump.exe'
$Config = [ordered]@{
    compiler = $Compiler
    objdump = $Objdump
    harness = $PSScriptRoot
    build = $Build
    isa = $Isa
    shard = $Shard
    jobs = $Jobs
    flags = @('/nologo', '/std:c++20', '/O2', '/DNDEBUG', '/EHsc', '/MD',
        '/clang:-ffp-contract=off', '/clang:-march=x86-64', '/clang:-mno-fma',
        '/clang:-ferror-limit=8', '/clang:-ftemplate-backtrace-limit=2', "/I$Root\Source", "/I$Work\Magnum", "/I$Work\matrix-build", "/imsvc$Vcl")
}
$Config | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath (Join-Path $Build 'build-config.json')
python "$PSScriptRoot\build-matrix.py" (Join-Path $Build 'build-config.json')
exit $LASTEXITCODE
