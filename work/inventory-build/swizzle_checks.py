import csv
from pathlib import Path

work = Path(__file__).resolve().parents[1]
with (work / 'benchmark-inventory.csv').open(newline='',encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
for n in (2,3,4):
    sw = [row for row in rows if row['family'] == f'vec{n}' and 'gather<' in row['magnum_call'] and not row['dex_api'].endswith('::get')]
    path = Path(__file__).parent / f'swizzles{n}.inc'
    path.write_text(''.join(f'    checkVector(a.{r["dex_api"].split("::")[-1]}(), {r["magnum_call"].removesuffix("(a)")}(m), __LINE__);\n' for r in sw), encoding='ascii')
    print(n, len(sw))
