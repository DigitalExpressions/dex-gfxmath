import argparse
import csv
import gzip
import re
import json
from collections import Counter, defaultdict
from pathlib import Path
from runpy import run_path
from statistics import median, quantiles


WORK=Path(__file__).resolve().parents[1]
GROUP="vec2"
DATA=WORK/"vec2-data"
PILOT=run_path(str(WORK/"benchmark/report-pilot.py"))
ISA={"sse2":"SSE2","avx2":"AVX2"}
SAMPLES=16


def read(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))


def collect_rounds(isa, cases, retries):
    samples={name:[] for name in cases}
    for number in range(1,4):
        samples_this_round=defaultdict(list)
        path=DATA/f"{isa}-round-{number}.csv.gz"
        for row in read(path):
            samples_this_round[row["case"]].append(row)
        assert samples_this_round.keys()==samples.keys(),path
        for name, rows in samples_this_round.items():
            samples[name].append(rows)
    if retries:
        for number in (4,5):
            samples_this_round=defaultdict(list)
            for block in range((len(retries)+119)//120):
                path=DATA/f"{isa}-retry-{number}-{block}.csv.gz"
                for row in read(path):
                    samples_this_round[row["case"]].append(row)
            assert samples_this_round.keys()==retries,(isa,number,samples_this_round.keys()^retries)
            for name,rows in samples_this_round.items():
                samples[name].append(rows)
    return samples


def summarize():
    expanded=read(DATA/"expansion.csv")
    definitions={f"{r['case']}_{shape}":r for r in expanded
                 for shape, enabled in (("cached",True),("dependent",r["dependent"]=="True"),("large",r["large"]=="True"))
                 if enabled}
    summary=[]
    retry_path=DATA/"retry-cases.json"
    retries=json.loads(retry_path.read_text(encoding="utf-8")) if retry_path.exists() else {}
    for isa, profile in ISA.items():
        checked={r["case"] for r in read(DATA/f"{isa}-check.csv.gz") if r["status"]=="checked"}
        assert checked==definitions.keys(),isa
        samples=collect_rounds(isa,definitions,set(retries.get(isa,[])))
        for name, groups in samples.items():
            for rows in groups:
                assert [int(r["sample"]) for r in rows]==list(range(SAMPLES)),(isa,name)
                assert sum(int(r["dex_first"]) for r in rows)==8,(isa,name)
                assert all(r["status"]=="ok" for r in rows),(isa,name)
            rows=[r for group in groups for r in group]
            dex=[float(r["dex_ns"]) for r in rows]
            mag=[float(r["magnum_ns"]) for r in rows]
            ratios=[m/d for d,m in zip(dex,mag,strict=True)]
            by_round=[median(float(r["magnum_ns"])/float(r["dex_ns"]) for r in group) for group in groups]
            low,high=PILOT["median_interval"](ratios)
            interval=PILOT["decision"](low,high)
            stable=all(PILOT["decision"](r,r)==interval for r in by_round)
            d,m=median(dex),median(mag)
            dq=quantiles(dex,n=10,method="inclusive")
            mq=quantiles(mag,n=10,method="inclusive")
            meta, definition=rows[0],definitions[name]
            base, shape=name.rsplit("_",1)
            kernel="dependent" if shape=="dependent" else "independent"
            summary.append({
                "isa":profile,"case":name,"function":meta["function"],"dex_type":meta["dex_type"],
                "precision":meta["precision"],"workload":meta["workload"],"lanes":meta["lanes"],
                "gfxmath_lines":definition["gfxmath_lines"],"dex_expression":definition["dex_expression"],
                "magnum_expression":definition["magnum_expression"],"records":meta["records"],
                "items":meta["items"],"sample_pairs":len(rows),"processes":len(groups),
                "dex_ns":f"{d:.6f}","magnum_ns":f"{m:.6f}","perf_lead_x":f"{max(d,m)/min(d,m):.6f}",
                "dex_p10_ns":f"{dq[0]:.6f}","dex_p90_ns":f"{dq[-1]:.6f}",
                "magnum_p10_ns":f"{mq[0]:.6f}","magnum_p90_ns":f"{mq[-1]:.6f}",
                "median_magnum_over_dex":f"{median(ratios):.6f}","ratio_ci95_low":f"{low:.6f}",
                "ratio_ci95_high":f"{high:.6f}","interval_outcome":interval,"winner":interval if stable else "Inconclusive",
                "round_ratio_medians":"/".join(f"{r:.6f}" for r in by_round),
                **{k:meta[k] for k in ("dex_input_stride","magnum_input_stride","dex_output_stride","magnum_output_stride",
                                     "dex_total_bytes","magnum_total_bytes","dex_max_abs","magnum_max_abs","pair_max_abs","tolerance")},
                **({"components":definition["components"]} if "components" in definition else {}),
                "dex_kernel":f"dex_{base}_{kernel}","magnum_kernel":f"mag_{base}_{kernel}",
                "raw_round1":f"{isa}-round-1.csv.gz",
            })
    return summary


def table(rows):
    lines=["| Instr set | Function | GfxMath vs Magnum | Perf lead | Winner |",
           "| --- | --- | ---: | ---: | --- |"]
    for r in rows:
        shape={"cached":"cached throughput","dependent":"dependent","large":"large throughput"}[r["workload"]]
        function=r["function"].replace("to_type<T>", "`to_type<T>`")
        lines.append(f"| {r['isa']} | {function} ({r['dex_type']}, {shape}) | "
                     f"{float(r['dex_ns']):.3f} / {float(r['magnum_ns']):.3f} | "
                     f"{float(r['perf_lead_x']):.3f}x | {r['winner']} |")
    return "\n".join(lines)


def counts(rows):
    for profile in ISA.values():
        for kind in ("scalar","SIMD"):
            batch=[r for r in rows if r["isa"]==profile and (r["lanes"]=="1")== (kind=="scalar")]
            print(profile,kind,len(batch),dict(Counter(r["winner"] for r in batch)))


def publish(rows):
    report=WORK/"benchmark-results.md"
    text=report.read_text(encoding="utf-8")
    start=text.index(f"## {GROUP}\n")
    following={"vec2":"vec3","vec3":"vec4","vec4":"Matrix"}[GROUP]
    stop=text.index(f"## {following}\n",start)
    intro=(DATA/"report-notes.md").read_text(encoding="utf-8").strip()
    if GROUP in {"vec3","vec4"}:
        intro=re.sub(r"\]\((?![a-z]+:)([^)#]+)\)",lambda m: "]("+str((DATA/m[1]).resolve().relative_to(WORK)).replace("\\","/")+")",intro)
    text=text[:start]+f"## {GROUP}\n\n"+intro+"\n\n"+table(rows)+"\n\n"+text[stop:]
    report.write_text(text,encoding="utf-8")


def main():
    global GROUP, DATA
    parser=argparse.ArgumentParser()
    parser.add_argument("--group", choices=("vec2","vec3","vec4"), default="vec2")
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    GROUP=args.group
    DATA=WORK/f"{GROUP}-data"
    summary=summarize()
    with (DATA/"summary.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    counts(summary)
    if args.publish:
        publish(summary)


if __name__=="__main__":
    main()
