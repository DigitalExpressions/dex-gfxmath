import csv
import ctypes
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import winreg
from datetime import datetime, timezone
from pathlib import Path


WORK = Path(__file__).resolve().parents[1]
BUILD = WORK / "pilot-build"
DATA = WORK / "pilot-data"
PROFILES = {"sse2": 2, "avx2": 8}
ROUNDS = 6
SAMPLES = 16
CPU = 4
CASE_COUNT = 34


def pin(cpu):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << cpu):
        raise ctypes.WinError(ctypes.get_last_error())


def text_output(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited {result.returncode}\n{result.stderr}\n{result.stdout}")
    return result.stdout, result.stderr


def write_environment():
    repo = WORK.parent
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    files = ("Source/GfxMath.h", "work/Magnum/MagnumMath.hpp", "work/Magnum/CorradePair.h",
             "work/benchmark/pilot.cpp", "work/benchmark/pilot-kernels.h", "work/benchmark/build-pilot.ps1")
    environment = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu,
        "logical_cpu": CPU,
        "logical_cpu_count": os.cpu_count(),
        "os": platform.platform(),
        "compiler": (BUILD / "compiler.txt").read_text(encoding="utf-8-sig").strip(),
        "gfxmath_revision": text_output(["git", "rev-parse", "HEAD"], repo)[0].strip(),
        "vcl2_xa64_revision": text_output(["git", "rev-parse", "HEAD"], repo.parent / "vcl2-xa64")[0].strip(),
        "source_sha256": {file: hashlib.sha256((repo / file).read_bytes()).hexdigest() for file in files},
        "flags": {isa: (BUILD / f"{isa}-flags.txt").read_text(encoding="utf-8-sig").splitlines() for isa in PROFILES},
        "seed": "0x6d2b79f5",
        "process_rounds": ROUNDS,
        "sample_pairs_per_round": SAMPLES,
        "target_sample_ns": 3_000_000,
    }
    (DATA / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")


def collect(isa, round_number=None):
    check = round_number is None
    tag = "check" if check else f"round-{round_number}"
    args = ["--check"] if check else ["--magnum-first"] if round_number % 2 == 0 else []
    stdout, stderr = text_output([str(BUILD / f"{isa}.exe"), *args], BUILD)
    path = DATA / f"{isa}-{tag}.csv"
    path.write_text(stdout, encoding="ascii", newline="")
    (DATA / f"{isa}-{tag}.txt").write_text(stderr, encoding="ascii")
    rows = list(csv.DictReader(io.StringIO(stdout)))
    assert f"VCL INSTRSET={PROFILES[isa]} FMA=off seed=0x6d2b79f5" in stderr, stderr
    assert f"Cases={CASE_COUNT} failures=0" in stderr, stderr
    groups = {}
    for row in rows:
        groups.setdefault(row["case"], []).append(row)
    assert len(groups) == CASE_COUNT, path
    for name, entries in groups.items():
        if check:
            assert len(entries) == 1 and entries[0]["status"] == "checked", (path, name)
        else:
            assert [int(r["sample"]) for r in entries] == list(range(SAMPLES)), (path, name)
            expected_order = [int((index % 2 == 0) != (round_number % 2 == 0)) for index in range(SAMPLES)]
            assert [int(r["dex_first"]) for r in entries] == expected_order, (path, name)
            for entry in entries:
                assert entry["status"] == "ok" and float(entry["dex_ns"]) > 0 and float(entry["magnum_ns"]) > 0, (path, name)
    print(f"{isa} {tag}: {len(groups)} validated cases", flush=True)
    return {name: entries[0] for name, entries in groups.items()}


SYMBOL = re.compile(r"^[0-9a-f]+ <([^>]+)>:")
INSTRUCTION = re.compile(r"^\s*([0-9a-f]+):\s+([a-z][a-z0-9]+)\s*(.*)$")
PACKED = re.compile(r"v?(?:add|sub|mul|div|max|min|sqrt)(?:ps|pd)$")
SSE2_FORBIDDEN = re.compile(
    r"^(?:v\w+|movddup|movsldup|movshdup|lddqu|haddp[sd]|hsubp[sd]|addsubp[sd]|"
    r"pshufb|palignr|pabs[bdw]|phadd\w*|phsub\w*|pmaddubsw|pmulhrsw|psign[bdw]|"
    r"blendp[sd]|blendvp[sd]|pblendw|pblendvb|ptest|dpp[sd]|insertps|extractps|roundp[sd]|"
    r"rounds[sd]|pmin[su][bd]|pmax[su][bd]|pminuw|pmaxuw|pmuldq|pmulld|packusdw|"
    r"pmov[sz]x\w+|pinsr[bdq]|pextr[bdq]|pcmpgtq|pcmpestr\w*|pcmpistr\w*|crc32|popcnt)$")


def kernel_symbols(isa):
    selected = {}
    name = None
    for line in (BUILD / f"{isa}.asm").read_text(encoding="utf-8-sig").splitlines():
        symbol = SYMBOL.match(line)
        if symbol:
            candidate = symbol[1]
            name = candidate if re.fullmatch(r"(?:dex|mag)_\w+_(?:dependent|independent)", candidate) else None
            if name:
                selected[name] = [line]
        elif line.startswith("Disassembly of section"):
            name = None
        elif name:
            selected[name].append(line)
    return selected


def summarize_kernel(isa, name, lines):
    code = [parsed.groups() for line in lines if (parsed := INSTRUCTION.match(line))]
    assert code, name
    for _, instruction, operands in code:
        if isa == "sse2":
            assert not SSE2_FORBIDDEN.match(instruction), (isa, name, instruction)
        else:
            assert not instruction.startswith(("vfm", "vfnm")), (isa, name, instruction)
            assert not re.search(r"\bzmm\d+\b|\{k\d+\}", operands), (isa, name, instruction)

    def packed_width(loop):
        widths = [256 if "ymm" in arg else 128 for _, op, arg in loop if PACKED.fullmatch(op)]
        return max(widths, default=0)

    loops = []
    for end, (address, instruction, operands) in enumerate(code):
        target = re.match(r"0x([0-9a-f]+)\b", operands)
        if instruction.startswith("j") and target and int(target[1], 16) < int(address, 16):
            body = [entry for entry in code[:end + 1] if int(entry[0], 16) >= int(target[1], 16)]
            if body:
                loops.append(body)
    assert loops, name
    loop = max(loops, key=lambda body: (packed_width(body), len(body)))
    return {
        "isa": isa, "kernel": name, "packed_width_bits": packed_width(loop),
        "loop_instructions": len(loop),
        "loop_rearrangements": sum(any(word in instruction for word in ("shuf", "perm", "unpck", "blend", "extract", "insert"))
                                   for _, instruction, _ in loop),
        "function_calls": sum(instruction.startswith("call") for _, instruction, _ in code),
    }


def audit(checked):
    summaries = []
    for isa, cases in checked.items():
        kernels = kernel_symbols(isa)
        expected = set()
        for case in cases.values():
            base, shape = case["case"].rsplit("_", 1)
            kind = "dependent" if shape == "dependent" else "independent"
            for library in ("dex", "mag"):
                expected.add(f"{library}_{base}_{kind}")
        assert kernels.keys() == expected, (isa, kernels.keys() ^ expected)
        (DATA / f"{isa}-kernels.asm").write_text(
            "\n".join("\n".join(body).rstrip() for body in kernels.values()) + "\n", encoding="utf-8")
        summaries.extend(summarize_kernel(isa, name, body) for name, body in sorted(kernels.items()))
        print(f"{isa}: inspected {len(kernels)} timed kernels", flush=True)
    assert any(row["packed_width_bits"] == 256 for row in summaries if row["isa"] == "avx2")
    with (DATA / "assembly-summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)


def main():
    DATA.mkdir(exist_ok=True)
    pin(CPU)
    write_environment()
    checked = {isa: collect(isa) for isa in PROFILES}
    audit(checked)
    if "--check" in sys.argv[1:]:
        return
    for round_number in range(1, ROUNDS + 1):
        targets = tuple(PROFILES)
        if round_number % 2 == 0:
            targets = tuple(reversed(targets))
        for isa in targets:
            result = collect(isa, round_number)
            assert result.keys() == checked[isa].keys(), (isa, round_number)


if __name__ == "__main__":
    main()
