import csv
import hashlib
import json
from pathlib import Path
from runpy import run_path
import sys

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
scope=run_path(str(HERE/"run-vec2.py"))["main"].__globals__
original_environment=scope["write_environment"]


def write_environment(cases):
    original_environment(cases)
    path=WORK/"quat-data/environment.json"
    env=json.loads(path.read_text())
    root=WORK.parent
    files=[f"work/benchmark/{name}" for name in
           ("quat-cases.py","quat-harness.h","quat-shard.cpp","quat-main.cpp",
            "build-quat.py","build-quat.ps1","run-quat.py","report-quat.py","run-vec2.py","report-vec2.py")]
    files.append("work/benchmark-inventory.csv")
    env["source_sha256"].update({name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files})
    path.write_text(json.dumps(env,indent=2)+"\n",encoding="utf-8")


def audit(cases):
    rows=[]
    for isa in scope["ISA"]:
        found=scope["kernels"](isa,cases)
        for name,body in sorted(found.items()):
            try:
                row=scope["PILOT"]["summarize_kernel"](isa,name,body)
            except AssertionError as error:
                if error.args!=(name,):
                    raise
                instructions=[p for line in body if (p:=scope["PILOT"]["INSTRUCTION"].match(line))]
                assert instructions,name
                row={"isa":isa,"kernel":name,"packed_width_bits":0,"loop_instructions":0,
                     "loop_rearrangements":0,"function_calls":sum(p[2].startswith("call") for p in instructions)}
            rows.append(row)
        path=WORK/"quat-data"/f"{isa}-kernels.asm"
        path.write_text("\n".join("".join(body).rstrip() for _,body in sorted(found.items()))+"\n",encoding="utf-8")
        print(f"{isa}: inspected {len(found)} case kernels",flush=True)
    with (WORK/"quat-data/assembly-summary.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    scope["TARGET_NS"]["quat"]=700_000
    scope["write_environment"]=write_environment
    scope["audit"]=audit
    sys.argv.extend(("--group","quat"))
    scope["main"]()


if __name__=="__main__":
    main()
