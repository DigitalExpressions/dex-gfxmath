import argparse
import csv
from collections import Counter
from pathlib import Path
from runpy import run_path
import re

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
DATA=WORK/"quat-data"
scope=run_path(str(HERE/"report-vec2.py"))["summarize"].__globals__
scope.update(GROUP="quat",DATA=DATA)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    rows=scope["summarize"]()
    with (DATA/"expansion.csv").open(newline="",encoding="utf-8") as file:
        cases={r["case"]:r for r in csv.DictReader(file)}
    for row in rows:
        case=cases[row["case"].rsplit("_",1)[0]]
        row.update({name:case[name] for name in ("conversion","feedback")})
    with (DATA/"summary.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for isa in ("SSE2","AVX2"):
        counts=Counter(r["winner"] for r in rows if r["isa"]==isa)
        print(isa,sum(counts.values()),dict(counts))
    if args.publish:
        report=WORK/"benchmark-results.md"
        text=report.read_text(encoding="utf-8")
        start=text.index("## Quaternion\n")
        stop=text.index("## What the pilot exposed\n",start)
        intro=(DATA/"report-notes.md").read_text(encoding="utf-8").strip()
        intro=re.sub(r"\]\((?![a-z]+:)([^)#]+)\)",lambda m: "]("+str((DATA/m[1]).resolve().relative_to(WORK)).replace("\\","/")+")",intro)
        report.write_text(text[:start]+"## Quaternion\n\n"+intro+"\n\n"+scope["table"](rows)+"\n\n"+text[stop:],encoding="utf-8")


if __name__=="__main__":
    main()
