"""Turns the research notes into what the app reads: form/content/<id>.json for each guide, js/guide-names.js, and the list of
files the app saves for offline use (form/files.json, with a matching cache name in sw.js).

Run: python3 tools/content.py            (expects the notes in ~/Developer/ForgeAssets/research)
"""
import glob
import gzip
import hashlib
import json
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
NOTES = os.environ.get('FORGE_RESEARCH', os.path.expanduser('~/Developer/ForgeAssets/research'))


def measured(key):
    """The numbers taken from the animation, so the page shows the same ones before and after the lifter has loaded."""
    data = gzip.open(os.path.join(ROOT, 'form', 'data', 'moves', f'{key}.bin')).read()
    return json.loads(data[8:8 + int.from_bytes(data[4:8], 'little')])['numbers']


def guide(d):
    out = {
        'id': d['id'], 'name': d.get('title') or d['name'], 'kicker': d['kicker'], 'captions': d['captions'],
        'steps': [{k: s[k] for k in ('title', 'phase', 'text', 'view', 'at') if s.get(k)} for s in d['steps']],
        'mistakes': [{k: m[k] for k in ('id', 'title', 'why', 'fix')} for m in d['mistakes']],
        'muscles': d['muscles'], 'numbers': measured(d['id']) or d['numbers'],
        'sources': [[s['name'], s['url'], s['what']] for s in d['sources']],
    }
    if d.get('numbersNote'):
        out['numbersNote'] = d['numbersNote']
    return out


def main():
    os.makedirs(os.path.join(ROOT, 'form', 'content'), exist_ok=True)
    names = {}
    for path in sorted(glob.glob(os.path.join(NOTES, '*.json'))):
        d = json.load(open(path))
        built = os.path.exists(os.path.join(ROOT, 'form', 'data', 'moves', f"{d['id']}.bin"))
        if not built:
            print(f"  no motion yet: {d['id']}")
            continue
        with open(os.path.join(ROOT, 'form', 'content', f"{d['id']}.json"), 'w') as handle:
            json.dump(guide(d), handle, ensure_ascii=False, separators=(',', ':'))
        names[d['id']] = [d['name'], *d['aliases']]
    lines = ',\n'.join(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in names.items())
    with open(os.path.join(ROOT, 'js', 'guide-names.js'), 'w') as handle:
        handle.write('// Made by tools/content.py: every form guide and the names people use for it.\nexport const GUIDE_NAMES = {\n' + lines + ',\n}\n')
    offline(names)
    print(f'{len(names)} guides')


def offline(names):
    """The lifter first, then every guide. The cache name changes whenever any of these files does."""
    lifter = ['js/vendor/three.js', 'form/data/human.bin', *sorted(f'form/data/{f}' for f in os.listdir(os.path.join(ROOT, 'form', 'data')) if f.endswith('.webp'))]
    files = lifter + [f for key in names for f in (f'form/content/{key}.json', f'form/data/moves/{key}.bin')]
    digest, total = hashlib.sha1(), 0
    for f in files:
        data = open(os.path.join(ROOT, f), 'rb').read()
        digest.update(data)
        total += len(data)
    cache = f'forge-guides-{digest.hexdigest()[:8]}'
    with open(os.path.join(ROOT, 'form', 'files.json'), 'w') as handle:
        json.dump({'cache': cache, 'files': files}, handle, separators=(',', ':'))
    path = os.path.join(ROOT, 'sw.js')
    code = re.sub(r"const GUIDES = '[^']*'", f"const GUIDES = '{cache}'", open(path).read())
    with open(path, 'w') as handle:
        handle.write(code)
    print(f'{cache}: {len(files)} files, {total / 1e6:.1f} MB for offline use')


if __name__ == '__main__':
    main()
