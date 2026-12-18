param([ValidateSet('sse2','avx2')][string] $Isa, [int] $Shard = -1)

$ErrorActionPreference = 'Stop'
$Work = Split-Path -Parent $PSScriptRoot
$Root = Split-Path -Parent $Work
$Vcl = Join-Path (Split-Path -Parent $Root) 'vcl2-xa64'
$Build = Join-Path $Work "vec2-build\$Isa"
New-Item -ItemType Directory -Force -Path $Build | Out-Null
$env:TEMP = $Build
$env:TMP = $Build
$env:VSCMD_SKIP_SENDTELEMETRY = '1'
$env:PATH = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer;' + $env:PATH
$Vs = 'C:\Program Files\Microsoft Visual Studio\18\Community'
& (Join-Path $Vs 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$Compiler = Join-Path $Vs 'VC\Tools\Llvm\x64\bin\clang-cl.exe'
$Objdump = Join-Path $Vs 'VC\Tools\Llvm\x64\bin\llvm-objdump.exe'
$Common = @(
    '/nologo', '/std:c++20', '/O2', '/DNDEBUG', '/EHsc', '/MD',
    '/clang:-ffp-contract=off', '/clang:-march=x86-64', '/clang:-mno-fma',
    '/clang:-ferror-limit=12', "/I$Root\Source", "/I$Work\Magnum", "/I$Work\vec2-build", "/imsvc$Vcl"
)
[string[]] $Target = if ($Isa -eq 'sse2') {
    '/DBENCH_ISA=2', '/clang:-mno-sse3', '/clang:-mno-avx'
} else {
    '/DBENCH_ISA=8', '/clang:-mavx2'
}

$Objects = @()
$Shards = if ($Shard -ge 0) { @($Shard) } else { @(0..7) }
foreach ($Index in $Shards) {
    $Obj = Join-Path $Build "shard-$Index.obj"
    & $Compiler @Common @Target "/DBENCH_SHARD=$Index" /c "$PSScriptRoot\vec2-shard.cpp" "/Fo$Obj"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    $Objects += $Obj
    & $Objdump -d -r --no-show-raw-insn --x86-asm-syntax=intel $Obj |
        Set-Content -Encoding utf8 -LiteralPath (Join-Path $Build "shard-$Index.asm")
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    Write-Output "$Isa shard $Index compiled and disassembled"
}
if ($Shard -ge 0) { exit 0 }

$Main = Join-Path $Build 'main.obj'
& $Compiler @Common @Target /c "$PSScriptRoot\vec2-main.cpp" "/Fo$Main"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$Exe = Join-Path $Build 'vec2.exe'
& $Compiler /nologo $Main @Objects "/Fe$Exe" /link /INCREMENTAL:NO /OPT:NOICF
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $Compiler --version | Set-Content -Encoding ascii -LiteralPath (Join-Path $Build 'compiler.txt')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
@($Common + $Target) | Set-Content -Encoding utf8 -LiteralPath (Join-Path $Build 'flags.txt')
