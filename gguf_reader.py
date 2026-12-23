"""Reads tensors straight from a GGUF file on disk, as numbers. Nothing is loaded on a GPU and the file is never written.

ler_gguf(path) -> {tensor name: {dims, tipo, arq, pos, bytes, n}}
ler_disco(t, ini, n) -> n float32 numbers of tensor t, starting at element ini
"""
import os
import struct

import numpy as np

TIPOS = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1',
         10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS',
         17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S',
         23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16'}
# types read with plain numpy: (elements per block, bytes per block)
SIMPLES = {'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'Q8_0': (32, 34)}
# every type that can be read as numbers (the ones not in SIMPLES go through the decoder of the `gguf` package)
LEITURA = dict(SIMPLES, Q4_0=(32, 18), Q4_1=(32, 20), Q5_0=(32, 22), Q5_1=(32, 24), Q4_K=(256, 144),
               Q5_K=(256, 176), Q6_K=(256, 210), Q3_K=(256, 110), Q2_K=(256, 84))
Q8 = np.dtype([('d', '<f2'), ('q', 'i1', 32)])


def fim(msg):
    """Stops the current request with a message for the person (the server turns it into an error answer)."""
    e = SystemExit(1)
    e.msg = msg
    raise e


def ler_gguf(caminho):
    f = open(caminho, 'rb')
    tam = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def u32():
        return struct.unpack('<I', f.read(4))[0]

    def u64():
        return struct.unpack('<Q', f.read(8))[0]

    def texto():
        return f.read(u64()).decode('utf-8', 'replace')

    def valor(t):
        if t == 8:
            return texto()
        if t == 9:
            it, n = u32(), u64()
            if it in tam:
                f.seek(tam[it] * n, 1)
                return None
            return [valor(it) for _ in range(n)]
        return f.read(tam[t])

    if f.read(4) != b'GGUF':
        fim(f'{caminho} is not a GGUF file')
    u32()
    nt, nk, alin = u64(), u64(), 32
    for _ in range(nk):
        k, t = texto(), u32()
        v = valor(t)
        if k == 'general.alignment':
            alin = struct.unpack('<I', v)[0]
    ts = []
    for _ in range(nt):
        nome, nd = texto(), u32()
        dims = [u64() for _ in range(nd)]
        ts.append((nome, dims, u32(), u64()))
    base = (f.tell() + alin - 1) // alin * alin
    f.close()
    saida = {}
    for nome, dims, tipo, off in ts:
        tn = TIPOS.get(tipo, str(tipo))
        n = int(np.prod(dims)) if dims else 1
        if tn in SIMPLES:
            e, b = SIMPLES[tn]
            nbytes = n // e * b
        else:
            nbytes = None  # size comes from the distance to the next tensor
        saida[nome] = {'dims': dims, 'tipo': tn, 'arq': caminho, 'pos': base + off, 'bytes': nbytes, 'n': n}
    ordem = sorted(saida.values(), key=lambda t: t['pos'])
    total = os.path.getsize(caminho)
    for i, t in enumerate(ordem):
        if t['bytes'] is None:
            t['bytes'] = (ordem[i + 1]['pos'] if i + 1 < len(ordem) else total) - t['pos']
    return saida


def para_numeros(tipo, bruto):
    if tipo == 'F32':
        return np.frombuffer(bruto, '<f4').copy()
    if tipo == 'F16':
        return np.frombuffer(bruto, '<f2').astype(np.float32)
    if tipo == 'BF16':
        return (np.frombuffer(bruto, '<u2').astype(np.uint32) << 16).view(np.float32)
    if tipo == 'Q8_0':
        a = np.frombuffer(bruto, Q8)
        return (a['d'].astype(np.float32)[:, None] * a['q']).reshape(-1)
    import gguf
    from gguf.quants import dequantize
    return dequantize(np.frombuffer(bruto, 'u1'), gguf.GGMLQuantizationType[tipo]).astype(np.float32).reshape(-1)


def ler_disco(t, ini, n):
    """n numbers of tensor t starting at element ini, read from the GGUF on disk."""
    if t['tipo'] not in LEITURA:
        fim(f'Type {t["tipo"]} cannot be read as numbers yet.')
    e, b = LEITURA[t['tipo']]
    b0, b1 = ini // e, -(-(ini + n) // e)
    with open(t['arq'], 'rb') as f:
        f.seek(t['pos'] + b0 * b)
        x = para_numeros(t['tipo'], f.read((b1 - b0) * b))
    return x[ini - b0 * e: ini - b0 * e + n]
