import json
from bisect import bisect_right
from pathlib import Path
import re
import sys

BASE = Path(__file__).parent
REPO = BASE.parents[1]
METHODS = {'CXXMethodDecl', 'CXXConstructorDecl', 'CXXConversionDecl', 'CXXDestructorDecl'}
DEX_CLASSES = {'vec2','vec3','vec4','Matrix4','Quaternion'}
MAG_CLASSES = {'Vector','Vector2','Vector3','Vector4','Vector2i','Vector3i','Vector4i','Matrix4','Quaternion','RectangularMatrix','Matrix','BoolVector'}


def objects(path):
    text = path.read_text(encoding='utf-8-sig')
    decoder = json.JSONDecoder()
    position = 0
    while position < len(text):
        match = re.search(r'\S', text[position:position + 500])
        if not match:
            break
        root, position = decoder.raw_decode(text, position + match.start())
        yield root


def declarations(node):
    if node['kind'] in {'FunctionTemplateDecl','FriendDecl'}:
        for child in node.get('inner', []):
            yield from declarations(child)
    elif node['kind'] in METHODS | {'FunctionDecl'} and not node.get('isImplicit'):
        yield node


def rows(which, isa):
    header = REPO / ('Source/GfxMath.h' if which == 'dex' else 'work/Magnum/MagnumMath.hpp')
    raw = header.read_bytes()
    starts = [0] + [m.end() for m in re.finditer(rb'\n', raw)]
    selected = DEX_CLASSES if which == 'dex' else MAG_CLASSES
    def location(n):
        loc = n.get('loc', {})
        loc = loc.get('expansionLoc', loc)
        return bisect_right(starts, loc['offset']) if 'offset' in loc else loc.get('line',0)

    def row(n, group):
        ns = 'dex' if which == 'dex' else 'Magnum::Math'
        return group, n['name'], n.get('type',{}).get('qualType',''), location(n), ns

    for root in objects(BASE / f'{which}-{isa}.json'):
        if root['kind'] != 'NamespaceDecl' or root.get('name') != ('dex' if which == 'dex' else 'Math'):
            continue
        root_file = Path(root.get('loc',{}).get('file','')).name.lower()
        if root_file != header.name.lower():
            continue
        for item in root.get('inner', []):
            if item.get('kind') == 'ClassTemplateDecl' and item.get('name') in selected:
                for record in item.get('inner', []):
                    if record.get('kind') != 'CXXRecordDecl' or not record.get('completeDefinition'):
                        continue
                    access = 'private' if record.get('tagUsed') == 'class' else 'public'
                    for entry in record.get('inner', []):
                        if entry['kind'] == 'AccessSpecDecl':
                            access = entry['access']
                        elif access == 'public' or entry['kind'] == 'FriendDecl':
                            for n in declarations(entry):
                                yield row(n, item['name'])
            elif item['kind'] in {'FunctionDecl','FunctionTemplateDecl'}:
                for n in declarations(item):
                    yield row(n, 'free')


if __name__ == '__main__':
    which, isa = sys.argv[1:]
    result = sorted(set(rows(which, isa)), key=lambda r: (r[0],r[3],r[1],r[2]))
    (BASE / f'{which}-{isa}.tsv').write_text(''.join(f'{g}\t{n}\t{t}\t{l}\t{ns}\n' for g,n,t,l,ns in result), encoding='utf-8')
    print(len(result))
