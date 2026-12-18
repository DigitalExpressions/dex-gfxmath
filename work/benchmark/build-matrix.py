import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def main():
    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    build = Path(config["build"])
    sources = Path(config["harness"])
    compiler = config["compiler"]
    isa = config["isa"]
    flags = config["flags"] + (["/DBENCH_ISA=2", "/clang:-mno-sse3", "/clang:-mno-avx"]
                               if isa=="sse2" else ["/DBENCH_ISA=8", "/clang:-mavx2"])

    inputs = [sources/name for name in ("matrix-harness.h","matrix-shard.cpp","vec3-harness.h",
                                         "vec2-harness.h","pilot-kernels.h")]
    root = sources.parents[1]
    inputs += [root/name for name in ("Source/GfxMath.h","work/Magnum/MagnumMath.hpp","work/Magnum/CorradePair.h")]
    inputs += sorted((root.parent/"vcl2-xa64").glob("*.h"))
    shared = hashlib.sha256()
    for path in [Path(__file__),Path(compiler),*inputs]:
        shared.update(path.read_bytes())
    shared.update(json.dumps(flags).encode())

    def compile_shard(index):
        obj = build/f"shard-{index}.obj"
        asm = build/f"shard-{index}.asm"
        cmd = [compiler,*flags,f"/DBENCH_SHARD={index}",f'/DCASES_FILE="cases-{index}.inc"',f'/DSPECS_FILE="specs-{index}.inc"', 
               "/c",str(sources/"matrix-shard.cpp"),f"/Fo{obj}"]
        stamp = build/f"shard-{index}.sha256"
        signature = shared.copy()
        for name in (f"cases-{index}.inc",f"specs-{index}.inc"):
            signature.update((build.parent/name).read_bytes())
        key = signature.hexdigest()
        if obj.is_file() and asm.is_file() and stamp.is_file() and stamp.read_text()==key:
            return str(obj)
        result = subprocess.run(cmd,capture_output=True,text=True)
        if result.returncode:
            log = build/f"shard-{index}-errors.txt"
            log.write_text(result.stdout+result.stderr,encoding="utf-8")
            errors = [line.strip() for line in result.stderr.splitlines() if ": error:" in line]
            raise RuntimeError(f"{isa} shard {index}: {errors[0] if errors else log}")
        source = (build.parent/f"cases-{index}.inc").read_text()
        symbols = []
        for name, dep in re.findall(r"^MATRIX_CASE\(([^,]+),.*?, (true|false), (?:true|false)\)$",source,re.M):
            modes = ("independent","dependent") if dep=="true" else ("independent",)
            symbols.extend(f"{side}_{name}_{mode}" for mode in modes for side in ("dex","mag"))
        assert symbols, index
        with asm.open("w",encoding="utf-8") as file:
            subprocess.run([config["objdump"],"-d","-r","--no-show-raw-insn","--x86-asm-syntax=intel",
                            "--disassemble-symbols="+",".join(symbols),str(obj)],
                           stdout=file,check=True)
        stamp.write_text(key,encoding="ascii")
        print(f"{isa} shard {index} compiled",flush=True)
        return str(obj)

    if config["shard"] >= 0:
        compile_shard(config["shard"])
        return
    shards = [int(i) for i in re.findall(r"SHARD\((\d+)\)",(build.parent/"shards.inc").read_text())]
    with concurrent.futures.ThreadPoolExecutor(max_workers=config["jobs"]) as pool:
        futures = {pool.submit(compile_shard,index): index for index in shards}
        built = {}
        for future in concurrent.futures.as_completed(futures):
            try:
                built[futures[future]] = future.result()
            except (RuntimeError,subprocess.CalledProcessError) as error:
                print(error,file=sys.stderr,flush=True)
        if len(built)!=len(shards):
            raise SystemExit(1)
        objects = [built[index] for index in shards]
    obj = build/"main.obj"
    subprocess.run([compiler,*flags,"/c",str(sources/"matrix-main.cpp"),f"/Fo{obj}"],check=True)
    subprocess.run([compiler,"/nologo",str(obj),*objects,f"/Fe{build/'matrix.exe'}",
                    "/link","/INCREMENTAL:NO","/OPT:NOICF"],check=True)
    (build/"compiler.txt").write_bytes(subprocess.check_output([compiler,"--version"]))
    (build/"flags.txt").write_text("\n".join(flags)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
