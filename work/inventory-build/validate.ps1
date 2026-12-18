$ErrorActionPreference = 'Stop'
$root = (Get-Item -LiteralPath "$PSScriptRoot/../..").FullName
$vcl = Join-Path (Split-Path -Parent $root) 'vcl2-xa64'
$env:TEMP = $PSScriptRoot
$env:TMP = $PSScriptRoot
$env:VSCMD_SKIP_SENDTELEMETRY = '1'
$env:PATH = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer;' + $env:PATH
$vs = 'C:\Program Files\Microsoft Visual Studio\18\Community'
& (Join-Path $vs 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$compiler = Join-Path $vs 'VC\Tools\Llvm\x64\bin\clang-cl.exe'
foreach ($Isa in 'sse2','avx2') {
    [string[]] $isaFlags = if ($Isa -eq 'sse2') {'/DEXPECTED_ISA=2','/clang:-mno-sse3','/clang:-mno-avx'} else {'/DEXPECTED_ISA=8','/clang:-mavx2'}
    & $compiler /nologo /std:c++20 /O1 /DNDEBUG /EHsc /MD /clang:-ffp-contract=off /clang:-march=x86-64 /clang:-mno-fma @isaFlags "/I$root\Source" "/I$root\work\Magnum" "/imsvc$vcl" "/Fe$PSScriptRoot\check-$Isa.exe" "/Fo$PSScriptRoot\check-$Isa.obj" "$PSScriptRoot\validate.cpp"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & "$PSScriptRoot\check-$Isa.exe"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
