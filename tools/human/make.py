"""Builds motion files. Usage: make.py [id ...] (no ids builds everything), or make.py --list.

Run: uv run --no-project --with numpy --with scipy python tools/human/make.py barbell-curl
"""
import importlib
import os
import pkgutil
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moves  # noqa: E402
from body import Body  # noqa: E402
from studio import OUT, Exercise, make  # noqa: E402


def catalogue():
    for _, name, _ in pkgutil.iter_modules(moves.__path__):
        importlib.import_module(f'moves.{name}')
    found, todo = {}, [Exercise]
    while todo:
        kind = todo.pop()
        todo += kind.__subclasses__()
        if kind.id and 'id' in vars(kind):
            found[kind.id] = kind
    return dict(sorted(found.items()))


def one(job):
    key, folder = job
    return make(catalogue()[key](), Body(), folder)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    folder = next((a[6:] for a in sys.argv if a.startswith('--out=')), OUT)
    known = catalogue()
    if '--list' in sys.argv:
        print('\n'.join(known))
        raise SystemExit
    missing = [a for a in args if a not in known]
    if missing:
        raise SystemExit(f'unknown exercise: {", ".join(missing)}')
    jobs = [(k, folder) for k in (args or known)]
    if len(jobs) == 1:
        good = [one(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            good = list(pool.map(one, jobs))
    print(f'{sum(good)} of {len(good)} pass every check')
