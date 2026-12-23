#!/usr/bin/env python3
"""Adds a model to weight-shapes and computes the shape of all its tensors.

  python compute.py add "Model name" model.gguf [more.gguf ...] [--id profile-id]
  python compute.py run <profile-id>      every drawable tensor (resumable: skips what is already stored)
  python compute.py list

`run` uses a third of the processor at low priority, so it can be left running. It only reads the GGUF.
To compute on top of a profile that ships with precomputed drawings, register the same GGUF with that profile's id.
"""
import json
import os
import sys

NUCLEOS = str(max(2, (os.cpu_count() or 4) // 3))        # leaves most of the processor to the rest of the machine
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, NUCLEOS)

import shapes


def rodar(perfil):
    try:
        os.nice(19)
    except (OSError, AttributeError):
        pass
    marca = shapes._marca(perfil)
    os.makedirs(os.path.dirname(marca), exist_ok=True)
    with open(marca, 'w') as f:
        json.dump({'pid': os.getpid()}, f)
    try:
        ts = shapes._tensores(perfil)
        nomes = [n for n, t in ts.items() if shapes._serve(t)]
        for i, n in enumerate(nomes):
            _, z, guardado = shapes._pega(n, perfil)
            if not guardado:
                print(f'{i + 1}/{len(nomes)} {n} {float(z["seg"]):.1f}s', flush=True)
        os.remove(marca)
        print('done:', len(nomes), 'tensors', flush=True)
    except BaseException as e:
        with open(marca, 'w') as f:
            json.dump({'pid': 0, 'erro': getattr(e, 'msg', None) or f'{type(e).__name__}: {e}'}, f)
        raise


def main():
    a = sys.argv[1:]
    try:
        if len(a) >= 3 and a[0] == 'add':
            pid = ''
            if '--id' in a:
                i = a.index('--id')
                pid = a[i + 1]
                del a[i:i + 2]
            pid = shapes.adicionar(a[1], a[2:], pid)
            print(f'added profile "{pid}" with {len(shapes._tensores(pid))} tensors. Next:  python compute.py run {pid}')
        elif len(a) == 2 and a[0] == 'run':
            rodar(shapes._qual(a[1]) if a[1] in shapes._perfis() else shapes.pv.fim(f'no profile called {a[1]}'))
        elif a == ['list']:
            for i, x in shapes._perfis().items():
                print(f'{i}\t{x["nome"]}')
        else:
            print(__doc__)
    except SystemExit as e:
        if getattr(e, 'msg', None):
            print(e.msg)
            sys.exit(1)
        raise


if __name__ == '__main__':
    main()
