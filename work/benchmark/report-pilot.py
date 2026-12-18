import csv
import json
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import median, quantiles


WORK = Path(__file__).resolve().parents[1]
DATA = WORK / "pilot-data"
PROFILES = {"sse2": "SSE2", "avx2": "AVX2"}
GROUPS = {"vec2": "vec2", "vec3": "vec3", "vec4": "vec4", "matrix": "Matrix", "quaternion": "Quaternion"}
UPPER_TIE = 1.03
LOWER_TIE = 1 / UPPER_TIE


def median_interval(values):
    """Two-sided 95% order-statistic interval for the median paired ratio."""
    data = sorted(values)
    n = len(data)
    tail = 0
    boundary = 0
    for k in range(n // 2):
        tail += comb(n, k)
        if 40 * tail > 2**n:
            break
        boundary = k
    return data[boundary], data[-1 - boundary]


def decision(low, high):
    if low > UPPER_TIE:
        return "GfxMath"
    if high < LOWER_TIE:
        return "MagnumMath"
    if low >= LOWER_TIE and high <= UPPER_TIE:
        return "Tie"
    return "Inconclusive"


def read(path):
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def summarize():
    summary = []
    rounds = json.loads((DATA / "environment.json").read_text(encoding="utf-8"))["process_rounds"]
    for isa, profile in PROFILES.items():
        cases = defaultdict(list)
        for number in range(1, rounds + 1):
            records = read(DATA / f"{isa}-round-{number}.csv")
            for record in records:
                cases[record["case"]].append((number, record))
        assert len(cases) == 34, isa
        checked = {r["case"] for r in read(DATA / f"{isa}-check.csv") if r["status"] == "checked"}
        assert cases.keys() == checked, isa
        for name, samples in cases.items():
            groups = [[row for rnd, row in samples if rnd == n] for n in range(1, rounds + 1)]
            assert all(len(group) == 16 and all(r["status"] == "ok" for r in group) for group in groups), (isa, name)
            rows = [r for _, r in samples]
            assert len(rows) == 16 * rounds, (isa, name)
            dex = [float(r["dex_ns"]) for r in rows]
            mag = [float(r["magnum_ns"]) for r in rows]
            ratios = [m / d for d, m in zip(dex, mag, strict=True)]
            low, high = median_interval(ratios)
            round_medians = [
                median(float(r["magnum_ns"]) / float(r["dex_ns"]) for r in group) for group in groups
            ]
            interval_outcome = decision(low, high)
            stable = all(decision(value, value) == interval_outcome for value in round_medians)
            winner = interval_outcome if stable else "Inconclusive"
            d, m = median(dex), median(mag)
            dq = quantiles(dex, n=10, method="inclusive")
            mq = quantiles(mag, n=10, method="inclusive")
            meta = rows[0]
            base, shape = name.rsplit("_", 1)
            kernel = "dependent" if shape == "dependent" else "independent"
            summary.append({
                "isa": profile, "group": meta["group"], "case": name, "function": meta["function"],
                "dex_type": meta["dex_type"], "precision": meta["precision"], "layout": meta["layout"],
                "workload": meta["workload"], "records": int(meta["records"]), "sample_pairs": len(rows),
                "dex_ns": f"{d:.6f}", "magnum_ns": f"{m:.6f}", "perf_lead_x": f"{max(d, m) / min(d, m):.6f}",
                "dex_p10_ns": f"{dq[0]:.6f}", "dex_p90_ns": f"{dq[-1]:.6f}",
                "magnum_p10_ns": f"{mq[0]:.6f}", "magnum_p90_ns": f"{mq[-1]:.6f}",
                "median_magnum_over_dex": f"{median(ratios):.6f}",
                "ratio_ci95_low": f"{low:.6f}", "ratio_ci95_high": f"{high:.6f}",
                "interval_outcome": interval_outcome, "winner": winner,
                "round_ratio_medians": "/".join(f"{value:.6f}" for value in round_medians),
                "dex_input_stride": meta["dex_input_stride"], "magnum_input_stride": meta["magnum_input_stride"],
                "dex_output_stride": meta["dex_output_stride"], "magnum_output_stride": meta["magnum_output_stride"],
                "dex_total_bytes": meta["dex_total_bytes"], "magnum_total_bytes": meta["magnum_total_bytes"],
                "dex_max_abs": meta["dex_max_abs"], "magnum_max_abs": meta["magnum_max_abs"],
                "pair_max_abs": meta["pair_max_abs"], "tolerance": meta["tolerance"],
                "dex_kernel": f"dex_{base}_{kernel}", "magnum_kernel": f"mag_{base}_{kernel}",
                "raw_round1": f"{isa}-round-1.csv",
            })
    return summary


def label(row):
    if row["workload"] == "dependent":
        return "dependent"
    if row["workload"] == "large":
        return "large throughput"
    return "cached throughput"


def tables(summary):
    out = []
    for family, title in GROUPS.items():
        out.extend([f"## {title}", "", "| Instr set | Function | GfxMath vs Magnum | Perf lead | Winner |",
                    "| --- | --- | ---: | ---: | --- |"])
        for row in summary:
            if row["group"] != family:
                continue
            d = float(row["dex_ns"])
            m = float(row["magnum_ns"])
            speed = float(row["perf_lead_x"])
            out.append(
                f"| {row['isa']} | {row['function']} ({row['dex_type']}, {label(row)}) | "
                f"{d:.3f} / {m:.3f} | {speed:.3f}x | {row['winner']} |"
            )
        out.append("")
    return "\n".join(out)


def main():
    summary = summarize()
    with (DATA / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(tables(summary), end="")


if __name__ == "__main__":
    main()
