import concurrent.futures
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

    def compile_shard(index):
        obj = build/f"shard-{index}.obj"
        asm = build/f"shard-{index}.asm"
        cmd = [compiler,*flags,f"/DBENCH_SHARD={index}",f'/DCASES_FILE="cases-{index}.inc"',
               "/c",str(sources/"vec3-shard.cpp"),f"/Fo{obj}"]
        result = subprocess.run(cmd,capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError(f"{isa} shard {index}\n{result.stdout}{result.stderr}")
        with asm.open("w",encoding="utf-8") as file:
            subprocess.run([config["objdump"],"-d","-r","--no-show-raw-insn","--x86-asm-syntax=intel",str(obj)],
                           stdout=file,check=True)
        print(f"{isa} shard {index} compiled",flush=True)
        return str(obj)

    if config["shard"] >= 0:
        compile_shard(config["shard"])
        return
    shards = [int(i) for i in re.findall(r"SHARD\((\d+)\)",(build.parent/"shards.inc").read_text())]
    with concurrent.futures.ThreadPoolExecutor(max_workers=config["jobs"]) as pool:
        objects = list(pool.map(compile_shard,shards))
    obj = build/"main.obj"
    subprocess.run([compiler,*flags,"/c",str(sources/"vec3-main.cpp"),f"/Fo{obj}"],check=True)
    subprocess.run([compiler,"/nologo",str(obj),*objects,f"/Fe{build/'vec3.exe'}",
                    "/link","/INCREMENTAL:NO","/OPT:NOICF"],check=True)
    (build/"compiler.txt").write_bytes(subprocess.check_output([compiler,"--version"]))
    (build/"flags.txt").write_text("\n".join(flags)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
