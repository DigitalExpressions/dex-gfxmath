import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from runpy import run_path


WORK = Path(__file__).resolve().parents[1]
GROUP = "vec2"
BUILD = WORK / "vec2-build"
DATA = WORK / "vec2-data"
PILOT = run_path(str(WORK / "benchmark/run-pilot.py"))
ISA = {"sse2": 2, "avx2": 8}
TARGET_NS = {"vec2": 700_000, "vec3": 350_000, "vec4": 220_000}
ROUNDS = 3
SAMPLES = 16
CPU = 4


def csv_rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def expansion():
    rows = csv_rows((BUILD / "expansion.csv").read_text(encoding="utf-8"))
    cases = {}
    for row in rows:
        for suffix, enabled in (("cached", True), ("dependent", row["dependent"] == "True"),
                                ("large", row["large"] == "True")):
            if enabled:
                cases[f"{row['case']}_{suffix}"] = row
    return cases


def run(isa, arguments):
    exe = BUILD / isa / f"{GROUP}.exe"
    return subprocess.run([str(exe), *arguments], cwd=exe.parent, capture_output=True, text=True, encoding="utf-8")


def read_raw(path):
    with gzip.open(path, "rt", encoding="ascii", newline="") as file:
        return list(csv.DictReader(file))


def save_raw(path, text):
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as file:
        file.write(text.encode("ascii"))


def collect(isa, selected, tag, check=False, magnum_first=False):
    expected = set(selected)
    checkpoint = DATA / f"{isa}-{tag}.csv.gz"
    expected_count = len(expected)
    override = []
    if expected_count != len(expansion()):
        for id in sorted(expected):
            override.extend(("--case", id))
    flags = ["--check"] if check else ["--magnum-first"] if magnum_first else []
    result = run(isa, [*flags, *override])
    save_raw(checkpoint, result.stdout)
    (DATA / f"{isa}-{tag}.txt").write_text(result.stderr, encoding="ascii")
    rows = csv_rows(result.stdout)
    failed = [r for r in rows if r["status"].startswith("failed")]
    if result.returncode or failed:
        details = [(r["case"],r["status"],r["dex_max_abs"],r["magnum_max_abs"],r["pair_max_abs"]) for r in failed]
        raise RuntimeError(f"{isa} {tag}: {result.stderr}\n{details}")
    assert f"VCL INSTRSET={ISA[isa]} FMA=off seed=0x6d2b79f5" in result.stderr, result.stderr
    assert f"Cases={expected_count} failures=0" in result.stderr, result.stderr
    observed = {}
    for row in rows:
        observed.setdefault(row["case"], []).append(row)
    assert observed.keys() == expected, (isa, tag, observed.keys() ^ expected)
    for case, record in observed.items():
        if check:
            assert len(record) == 1 and record[0]["status"] == "checked", (isa, case)
            continue
        assert [int(r["sample"]) for r in record] == list(range(SAMPLES)), (isa, case)
        assert [int(r["dex_first"]) for r in record] == [int((i % 2 == 0) != magnum_first) for i in range(SAMPLES)]
        assert all(r["status"] == "ok" and float(r["dex_ns"]) > 0 and float(r["magnum_ns"]) > 0 for r in record)
    print(f"{isa} {tag}: {expected_count} validated cases", flush=True)


def kernels(isa, cases):
    expected = set()
    for id in cases:
        base, workload = id.rsplit("_", 1)
        kind = "dependent" if workload == "dependent" else "independent"
        expected.update(f"{side}_{base}_{kind}" for side in ("dex","mag"))
    found = {}
    for path in sorted((BUILD / isa).glob("shard-*.asm")):
        name = None
        with path.open(encoding="utf-8-sig") as file:
            for line in file:
                symbol = PILOT["SYMBOL"].match(line)
                if symbol:
                    name = symbol[1] if symbol[1] in expected else None
                    if name:
                        assert name not in found, name
                        found[name] = [line]
                elif line.startswith("Disassembly of section"):
                    name = None
                elif name:
                    found[name].append(line)
    assert found.keys() == expected, (isa, found.keys() ^ expected)
    return found


def audit(cases):
    rows = []
    for isa in ISA:
        selected = {}
        found = kernels(isa, cases)
        for name, body in sorted(found.items()):
            try:
                summary = PILOT["summarize_kernel"](isa, name, body)
            except AssertionError as error:
                if error.args != (name,):
                    raise
                # Some trivial copies and initialization kernels have no loop.
                instructions = [p for line in body if (p := PILOT["INSTRUCTION"].match(line))]
                assert instructions, name
                summary = {"isa":isa,"kernel":name,"packed_width_bits":0,"loop_instructions":0,
                           "loop_rearrangements":0,"function_calls":sum(p[2].startswith("call") for p in instructions)}
            rows.append(summary)
            match = re.fullmatch(
                rf"(?:dex|mag)_(?:dot(?:_free)?|cross|add|div|mod|normalizedx?|exp|pow_vector|step|floor|ceil|sin|cos|select|with_w|nlerp|horizontal_add3|greaterThan_masked|get0123?|set0123|swizzle_(?:yx|wzyx)|load(?:_a)?|store(?:_a)?)_"
                rf"{GROUP}(?:[fd](?:pc|pd|2|4|8|16)?)_(?:independent|dependent)",name)
            if match:
                selected[name] = body
        (DATA / f"{isa}-example-kernels.asm").write_text(
            "\n".join("".join(body).rstrip() for body in selected.values()) + "\n",encoding="utf-8")
        print(f"{isa}: inspected {len(found)} case kernels", flush=True)
    with (DATA / "assembly-summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_environment(cases):
    pilot = json.loads((WORK / "pilot-data/environment.json").read_text(encoding="utf-8"))
    files = ("Source/GfxMath.h","work/Magnum/MagnumMath.hpp","work/Magnum/CorradePair.h",
             "work/benchmark/vec2-cases.py","work/benchmark/vec2-harness.h","work/benchmark/vec2-main.cpp",
             "work/benchmark/vec2-shard.cpp","work/benchmark/pilot-kernels.h","work/benchmark/build-vec2.ps1")
    if GROUP in {"vec3","vec4"}:
        files += tuple(f"work/benchmark/vec3-{name}" for name in ("cases.py","harness.h","main.cpp","shard.cpp"))
        files += ("work/benchmark/build-vec3.py","work/benchmark/build-vec3.ps1")
    if GROUP=="vec4":
        files += tuple(f"work/benchmark/vec4-{name}" for name in ("cases.py","harness.h","main.cpp","shard.cpp"))
        files += ("work/benchmark/build-vec4.py","work/benchmark/build-vec4.ps1","work/benchmark-inventory.csv",
                  "work/benchmark/run-vec2.py","work/benchmark/report-vec2.py")
    text_output = PILOT["text_output"]
    repo = WORK.parent
    env = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": pilot["cpu"], "logical_cpu": CPU, "os": pilot["os"],
        "compiler": (BUILD/"sse2"/"compiler.txt").read_text(encoding="utf-8-sig").strip(),
        "gfxmath_revision": text_output(["git","rev-parse","HEAD"],repo)[0].strip(),
        "vcl2_xa64_revision": text_output(["git","rev-parse","HEAD"],repo.parent/"vcl2-xa64")[0].strip(),
        "source_sha256": {name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in files},
        "flags": {isa:(BUILD/isa/"flags.txt").read_text(encoding="utf-8-sig").splitlines() for isa in ISA},
        "seed":"0x6d2b79f5", "initial_rounds":ROUNDS, "pairs_per_round":SAMPLES,
        "initial_cases_per_isa":len(cases), "target_sample_ns":TARGET_NS[GROUP],
    }
    (DATA/"environment.json").write_text(json.dumps(env,indent=2)+"\n", encoding="utf-8")


def main():
    global GROUP, BUILD, DATA
    parser=argparse.ArgumentParser()
    parser.add_argument("--group", choices=TARGET_NS, default="vec2")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--only-isa", choices=ISA)
    args=parser.parse_args()
    GROUP=args.group
    BUILD=WORK/f"{GROUP}-build"
    DATA=WORK/f"{GROUP}-data"
    DATA.mkdir(exist_ok=True)
    PILOT["pin"](CPU)
    cases=expansion()
    if args.retry:
        noisy=csv_rows((DATA/"summary.csv").read_text(encoding="utf-8"))
        eligible = {isa: {r["case"] for r in noisy if r["isa"].lower()==isa and r["winner"]=="Inconclusive"}
                    for isa in ISA}
        (DATA/"retry-cases.json").write_text(json.dumps({isa:sorted(ids) for isa,ids in eligible.items()},indent=2)+"\n")
        for number in (4,5):
            order=tuple(reversed(ISA)) if number%2==0 else tuple(ISA)
            for isa in order:
                ids=eligible[isa]
                if not ids:
                    continue
                # Windows limits the length of a process command line.
                names=sorted(ids)
                for start in range(0,len(names),120):
                    collect(isa,names[start:start+120],f"retry-{number}-{start//120}",magnum_first=number%2==0)
        return
    if args.only_isa:
        collect(args.only_isa,cases,"check",check=True)
        return
    write_environment(cases)
    (DATA/"expansion.csv").write_bytes((BUILD/"expansion.csv").read_bytes())
    for isa in ISA:
        collect(isa,cases,"check",check=True)
    audit(cases)
    if args.check:
        return
    (DATA/"retry-cases.json").write_text("{}\n",encoding="utf-8")
    for number in range(1, ROUNDS+1):
        order=tuple(ISA) if number%2 else tuple(reversed(ISA))
        for isa in order:
            collect(isa,cases,f"round-{number}",magnum_first=number%2==0)


if __name__=="__main__":
    main()
