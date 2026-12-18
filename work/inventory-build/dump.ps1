param([ValidateSet('dex','magnum')][string] $Library, [ValidateSet('sse2','avx2')][string] $Isa)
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
$filter = if ($Library -eq 'dex') {'dex'} else {'Magnum::Math'}
[string[]] $isaFlags = if ($Isa -eq 'sse2') {'/clang:-mno-sse3','/clang:-mno-avx'} else {'/clang:-mavx2'}
& $compiler /nologo /std:c++20 /DNDEBUG /EHsc /clang:-march=x86-64 /clang:-mno-fma @isaFlags /clang:-fsyntax-only /clang:-Xclang /clang:-ast-dump=json /clang:-Xclang "/clang:-ast-dump-filter=$filter" "/I$root\Source" "/I$root\work\Magnum" "/imsvc$vcl" "$PSScriptRoot\$Library.cpp" | Set-Content -LiteralPath "$PSScriptRoot/$Library-$Isa.json" -Encoding utf8
exit $LASTEXITCODE

