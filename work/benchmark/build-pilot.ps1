$ErrorActionPreference = 'Stop'
$Work = Split-Path -Parent $PSScriptRoot
$Root = Split-Path -Parent $Work
$Vcl = Join-Path (Split-Path -Parent $Root) 'vcl2-xa64'
$Build = Join-Path $Work 'pilot-build'
New-Item -ItemType Directory -Force -Path $Build | Out-Null
$env:TEMP = $Build
$env:TMP = $Build
$env:VSCMD_SKIP_SENDTELEMETRY = '1'
$env:PATH = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer;' + $env:PATH
$Vs = 'C:\Program Files\Microsoft Visual Studio\18\Community'
& (Join-Path $Vs 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$Compiler = Join-Path $Vs 'VC\Tools\Llvm\x64\bin\clang-cl.exe'
$Objdump = Join-Path $Vs 'VC\Tools\Llvm\x64\bin\llvm-objdump.exe'

& $Compiler --version | Set-Content -Encoding ascii -LiteralPath (Join-Path $Build 'compiler.txt')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$Common = @(
    '/nologo', '/std:c++20', '/O2', '/DNDEBUG', '/EHsc', '/MD',
    '/clang:-ffp-contract=off', '/clang:-march=x86-64', '/clang:-mno-fma',
    "/I$Root\Source", "/I$Work\Magnum", "/imsvc$Vcl"
)
foreach ($Isa in 'sse2', 'avx2') {
    [string[]] $Target = if ($Isa -eq 'sse2') {
        '/DBENCH_ISA=2', '/clang:-mno-sse3', '/clang:-mno-avx'
    } else {
        '/DBENCH_ISA=8', '/clang:-mavx2'
    }
    $Obj = Join-Path $Build "$Isa.obj"
    $Exe = Join-Path $Build "$Isa.exe"
    & $Compiler @Common @Target /c "$PSScriptRoot\pilot.cpp" "/Fo$Obj"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $Compiler /nologo $Obj "/Fe$Exe" /link /INCREMENTAL:NO /OPT:NOICF
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $Objdump -d -r --no-show-raw-insn --x86-asm-syntax=intel $Obj |
        Set-Content -Encoding utf8 -LiteralPath (Join-Path $Build "$Isa.asm")
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    @($Common + $Target) | Set-Content -Encoding utf8 -LiteralPath (Join-Path $Build "$Isa-flags.txt")
}
