"""weight-shapes: the shape of every weight tensor of a language model.

A 2D tensor becomes a cloud of points (each row, or each column, is one point) and the cloud is looked at along the three
directions in which it varies the most. Everything is read from the GGUF file on disk: no GPU, nothing is loaded, nothing is
written to the model. Results are kept under data/<profile>/ so the second time they open at once.

A profile is one model. It has its drawings in one of two places:
  data/<profile>/cache/*.npz     computed here from the GGUF (see compute.py)
  data/<profile>/pack-*.zip      precomputed drawings shipped with the project (no GGUF needed to look at them)
"""
import base64
import glob
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np

import gguf_reader as pv

AQUI = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(AQUI, 'data')
CALC = threading.Lock()
TETO = 800 << 20        # numbers per tensor (a token table can have hundreds of millions)
VERSAO = 4
FRACOES = np.logspace(-3, 0, 16)
ORDEM = {'dias': 'roda', 'meses': 'roda', 'numeros': 'linha'}     # how to link the points of a word group
PRIMEIROS = ['dias', 'meses', 'numeros', 'cores']
_MAPA = {}
_PF = {}            # profile -> (key, tensor index)
_PACK = {}          # profile -> (key, {member: zip path})
_FILHOS = {}        # profile -> process computing its tensors


# ---------------------------------------------------------------- profiles and where the drawings live

def _json(arq, falta=None):
    try:
        with open(arq, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return falta


def _grava(arq, d):
    os.makedirs(os.path.dirname(arq), exist_ok=True)
    with open(arq + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(arq + '.tmp', arq)


def _perfis():
    """{id: {nome, arquivos}}: the shipped profiles (data/<id>/index.json) plus the ones added here (data/profiles.json)."""
    ps = {}
    achados = [(a, _json(a, {}) or {}) for a in glob.glob(os.path.join(DADOS, '*', 'index.json'))]
    for a, ind in sorted(achados, key=lambda x: (x[1].get('ordem', 99), x[0])):        # 'ordem' in index.json: which model opens first
        ps[os.path.basename(os.path.dirname(a))] = {'nome': ind.get('nome', ''), 'arquivos': []}
    for i, x in (_json(os.path.join(DADOS, 'profiles.json'), {}) or {}).items():
        ps[i] = {'nome': x.get('nome') or ps.get(i, {}).get('nome') or i, 'arquivos': list(x.get('arquivos') or [])}
    return ps


def _qual(perfil):
    """Requested profile if it exists, otherwise the first one."""
    ps = _perfis()
    if perfil in ps:
        return perfil
    if not ps:
        pv.fim('No model yet. Add one with:  python compute.py add "Model name" /path/to/model.gguf')
    return next(iter(ps))


def _chave(t):
    try:
        mt = int(os.path.getmtime(t['arq']))
    except OSError:
        mt = 0
    return hashlib.sha1(f'{VERSAO}|{os.path.basename(t["arq"])}|{t["pos"]}|{t["bytes"]}|{mt}'.encode()).hexdigest()[:20]


def _tensores(perfil):
    """Tensor index of a profile: {name: {dims, tipo, n, chave[, arq, pos, bytes]}}. 'arq' is there only when the GGUF is on
    this machine; without it the tensor can be looked at (if its drawing is shipped) but not computed."""
    x = _perfis().get(perfil)
    if x is None:
        pv.fim('That model profile does not exist.')
    arqs = [a for a in x['arquivos'] if os.path.exists(a)]
    ind = os.path.join(DADOS, perfil, 'index.json')
    k = (tuple(arqs), os.path.getmtime(ind) if os.path.exists(ind) else 0)
    if _PF.get(perfil, (None, None))[0] != k:
        ts = {n: dict(t) for n, t in ((_json(ind, {}) or {}).get('tensores') or {}).items()}
        for a in arqs:
            for n, t in pv.ler_gguf(a).items():
                ts[n] = dict(t, chave=ts[n]['chave'] if n in ts else _chave(t))       # a shipped drawing keeps its key
        if not ts:
            pv.fim('The model file of this profile is not on this machine: ' + ', '.join(x['arquivos']))
        _PF[perfil] = (k, ts)
    return _PF[perfil][1]


def _packs(perfil):
    arqs = sorted(glob.glob(os.path.join(DADOS, perfil, 'pack-*.zip')))
    k = tuple((a, os.path.getmtime(a)) for a in arqs)
    if _PACK.get(perfil, (None, None))[0] != k:
        m = {}
        for a in arqs:
            with zipfile.ZipFile(a) as z:
                for n in z.namelist():
                    m[n] = a
        _PACK[perfil] = (k, m)
    return _PACK[perfil][1]


def _tem(perfil, membro):
    return os.path.exists(os.path.join(DADOS, perfil, 'cache', membro)) or membro in _packs(perfil)


def _le(perfil, membro):
    """A stored drawing: first what was computed here, then the shipped packs."""
    try:
        arq = os.path.join(DADOS, perfil, 'cache', membro)
        if os.path.exists(arq):
            with np.load(arq) as z:
                return {k: z[k] for k in z.files}
        pack = _packs(perfil).get(membro)
        if pack:
            with zipfile.ZipFile(pack) as zf:
                with np.load(io.BytesIO(zf.read(membro))) as z:
                    return {k: z[k] for k in z.files}
    except Exception:
        pass
    return None


def _guarda(perfil, membro, z):
    arq = os.path.join(DADOS, perfil, 'cache', membro)
    os.makedirs(os.path.dirname(arq), exist_ok=True)
    with open(arq + '.tmp', 'wb') as f:
        np.savez(f, **z)
    os.replace(arq + '.tmp', arq)


def _serve(t):
    d = t['dims']
    return len(d) == 2 and min(d) >= 16 and t['n'] <= TETO and t['tipo'] in pv.LEITURA


def _fam(nome):
    m = re.match(r'blk\.(\d+)\.(.+?)(\.weight)?$', nome)
    return (m.group(2), int(m.group(1))) if m else (re.sub(r'\.weight$', '', nome), None)


# ---------------------------------------------------------------- the math

def _matriz(t):
    if 'arq' not in t:
        pv.fim('This drawing is not precomputed and the model file is not on this machine. To compute it, download the GGUF and '
               'register it:  python compute.py add "Model name" /path/to/model.gguf --id <this profile id>')
    d = t['dims']
    W = np.empty((d[1], d[0]), np.float32)
    passo = max(1, (64 << 20) // d[0])
    for i in range(0, d[1], passo):
        j = min(d[1], i + passo)
        W[i:j] = pv.ler_disco(t, i * d[0], (j - i) * d[0]).reshape(j - i, d[0])
    return W


def _forma(A, k=3):
    """A (M, n) with n <= M. Returns the M points and the n points, each cloud centred and seen along its k strongest
    directions, and how much of the variation of each cloud lies in each direction."""
    M, n = A.shape
    G0 = np.zeros((n, n), np.float64)
    passo = max(1, (256 << 20) // (n * 4))
    for i in range(0, M, passo):
        b = A[i:i + passo]
        G0 += (b.T @ b).astype(np.float64)
    mu = A.mean(0, dtype=np.float64)
    nu = A.mean(1, dtype=np.float64)
    lam, V = np.linalg.eigh(G0 - M * np.outer(mu, mu))
    lam, V = np.maximum(lam[::-1], 0), V[:, ::-1]
    grande = (A @ V[:, :k].astype(np.float32)) - (mu @ V[:, :k]).astype(np.float32)
    a = (nu.astype(np.float32) @ A).astype(np.float64)
    um = np.ones(n)
    lam2, V2 = np.linalg.eigh(G0 - np.outer(a, um) - np.outer(um, a) + float(nu @ nu) * np.outer(um, um))
    lam2, V2 = np.maximum(lam2[::-1], 0), V2[:, ::-1]
    pequeno = (V2[:, :k] * np.sqrt(lam2[:k])).astype(np.float32)
    return grande, pequeno, (lam / (lam.sum() or 1)).astype(np.float32), (lam2 / (lam2.sum() or 1)).astype(np.float32)


def _quant(P):
    """Points as integers from -32767 to 32767: the 3 directions on the same scale (the shape is not stretched); a point very
    far away stays on the border."""
    xy = P[:, :2] - np.median(P[:, :2], 0)
    r = float(np.percentile(np.abs(xy), 99.8)) * 1.12 or 1.0
    q = np.empty((len(P), 3), np.int16)
    q[:, :2] = np.round(np.clip(xy / r, -1, 1) * 32767)
    q[:, 2] = np.round(np.clip((P[:, 2] - np.median(P[:, 2])) / r, -1, 1) * 32767)     # 3rd direction on the same scale: it is the depth
    return q


def _feitio(W):
    """Numbers that describe the character of a tensor regardless of its size: how the values are distributed and how much
    the rows and the columns differ in strength."""
    am = W.reshape(-1)[:: max(1, W.size // 1_000_000)]
    q = np.percentile(np.abs(am), [50, 90, 99, 99.9, 99.99]) / (float(am.std()) or 1.0)
    nl = np.sqrt(np.einsum('ij,ij->i', W, W, dtype=np.float64))
    nc = np.sqrt(np.einsum('ij,ij->j', W, W, dtype=np.float64))
    extra = [nl.std() / (nl.mean() or 1), np.log(max(nl.max(), 1e-30) / (nl.mean() or 1)), nc.std() / (nc.mean() or 1), np.log(max(nc.max(), 1e-30) / (nc.mean() or 1))]
    return np.concatenate([np.log(np.maximum(q, 1e-30)), extra]).astype(np.float32)


def _curva(e):
    """How much of the variation is already in the first directions, at 16 fixed fractions of the number of directions."""
    c = np.concatenate([[0.0], np.cumsum(e, dtype=np.float64)])       # c[k] = share of the first k directions
    return np.interp(FRACOES * len(e), np.arange(len(c)), c)


def _juntas(W, k=3):
    """Rows and columns of the same tensor in the same space. Not centred: W = U S Vt, row i goes to U[i]*sqrt(S) and column j
    to V[j]*sqrt(S), so the product of a row point and a column point is the weight W[i, j], in the part the k directions
    show. Each cloud is put on the same radius (scaling a whole cloud does not change which side each point is on)."""
    virou = W.shape[0] < W.shape[1]
    A = np.ascontiguousarray(W.T) if virou else W
    M, n = A.shape
    G = np.zeros((n, n), np.float64)
    passo = max(1, (256 << 20) // (n * 4))
    for i in range(0, M, passo):
        b = A[i:i + passo]
        G += (b.T @ b).astype(np.float64)
    lam, V = np.linalg.eigh(G)
    lam, V = np.maximum(lam[::-1], 0), V[:, ::-1]
    rs = np.sqrt(np.sqrt(lam[:k]))
    pequeno = V[:, :k] * rs
    grande = (A @ V[:, :k].astype(np.float32)).astype(np.float64) / np.maximum(rs, 1e-30)
    linhas, colunas = (pequeno, grande) if virou else (grande, pequeno)
    partes = []
    for P in (linhas, colunas):
        raio = np.sqrt((P * P).sum(1))
        P = P / (float(np.percentile(raio, 99.5)) * 1.1 or 1.0)
        raio = np.sqrt((P * P).sum(1))
        partes.append(P / np.maximum(raio, 1.0)[:, None])       # a point very far away comes to the border without changing side
    return np.round(np.concatenate(partes) * 32767).astype(np.int16), (lam / (lam.sum() or 1)).astype(np.float32)


# ---------------------------------------------------------------- one tensor

def _pega(nome, perfil):
    t = _tensores(perfil).get(nome)
    if not t or not _serve(t):
        pv.fim('This tensor has no 2D shape to draw.')
    membro = t['chave'] + '.npz'
    z = _le(perfil, membro)
    if z:
        return t, z, True
    with CALC:
        z = _le(perfil, membro)
        if z:
            return t, z, True
        t0 = time.time()
        W = _matriz(t)
        aq = _feitio(W)
        virou = W.shape[0] < W.shape[1]
        A = np.ascontiguousarray(W.T) if virou else W
        del W
        grande, pequeno, eg, ep = _forma(A)
        del A
        linhas, colunas, el, ec = (pequeno, grande, ep, eg) if virou else (grande, pequeno, eg, ep)
        z = {'pl': _quant(linhas), 'pc': _quant(colunas), 'el': el, 'ec': ec, 'aq': aq, 'seg': np.float32(time.time() - t0)}
        _guarda(perfil, membro, z)
        return t, z, False


def _pega_juntas(nome, perfil):
    t = _tensores(perfil).get(nome)
    if not t or not _serve(t):
        pv.fim('This tensor has no 2D shape to draw.')
    membro = 'j/' + t['chave'] + '.npz'
    z = _le(perfil, membro)
    if z:
        return t, z, True
    with CALC:
        z = _le(perfil, membro)
        if z:
            return t, z, True
        t0 = time.time()
        pj, ej = _juntas(_matriz(t))
        z = {'pj': pj, 'ej': ej, 'seg': np.float32(time.time() - t0)}
        _guarda(perfil, membro, z)
        return t, z, False


# ---------------------------------------------------------------- routes (each takes the request as a dict, returns a dict)

def r_estado(q):
    perfil = _qual(q.get('perfil') or '')
    fam = {}
    for nome, t in _tensores(perfil).items():
        if not _serve(t):
            continue
        f, c = _fam(nome)
        fam.setdefault(f, {'id': f, 'dims': t['dims'], 'tipo': t['tipo'], 'itens': []})['itens'].append([c, nome])
    lista = sorted(fam.values(), key=lambda x: (x['itens'][0][0] is None, x['id']))
    for x in lista:
        x['itens'].sort(key=lambda i: -1 if i[0] is None else i[0])
    nomes = _json(os.path.join(DADOS, perfil, 'names.json'), {}) or {}      # optional: friendly names of tensor types and layers
    return {'familias': lista, 'sem_modelo': False, 'nomes': nomes.get('nomes') or {}, 'camadas': nomes.get('camadas') or {},
            'perfil': perfil, 'principal': True, 'perfis': [{'id': i, 'nome': x['nome'] or i, 'principal': False} for i, x in _perfis().items()]}


def r_ver(q):
    nome, perfil = q.get('t') or '', _qual(q.get('perfil') or '')
    if q.get('lado') == 'juntas':
        t, z, guardado = _pega_juntas(nome, perfil)
        P, e, d = z['pj'], z['ej'], t['dims']
        return {'nome': nome, 'dims': d, 'tipo': t['tipo'], 'lado': 'juntas', 'pontos': int(len(P)), 'nl': d[1], 'nc': d[0],
                'duas': float(e[:2].sum()), 'tres': float(e[:3].sum()),
                'meia': int(np.searchsorted(np.cumsum(e, dtype=np.float64), 0.5)) + 1, 'direcoes': int(len(e)),
                'espectro': [round(float(x), 5) for x in e[:200] / (float(e[0]) or 1)],
                'guardado': guardado, 'seg': round(float(z['seg']), 1),
                'dados': base64.b64encode(np.ascontiguousarray(P, '<i2').tobytes()).decode()}
    lado = 'colunas' if q.get('lado') == 'colunas' else 'linhas'
    t, z, guardado = _pega(nome, perfil)
    P, e = (z['pl'], z['el']) if lado == 'linhas' else (z['pc'], z['ec'])
    d = t['dims']
    return {'nome': nome, 'dims': d, 'tipo': t['tipo'], 'lado': lado, 'pontos': int(len(P)),
            'tamanho': d[0] if lado == 'linhas' else d[1], 'duas': float(e[:2].sum()), 'tres': float(e[:3].sum()), 'primeira': float(e[0]),
            'meia': int(np.searchsorted(np.cumsum(e, dtype=np.float64), 0.5)) + 1, 'direcoes': int(len(e)),
            'espectro': [round(float(x), 5) for x in e[:200] / (float(e[0]) or 1)],
            'guardado': guardado, 'seg': round(float(z['seg']), 1),
            'dados': base64.b64encode(np.ascontiguousarray(P, '<i2').tobytes()).decode()}


def _plano(C):
    """Words (n, dim) -> position along the 3 strongest directions of the cloud (same scale) and how much the first 2 and 3 show."""
    X = C - C.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    P = np.zeros((len(C), 3))
    P[:, :min(3, len(S))] = (U * S)[:, :3]
    e = S ** 2 / ((S ** 2).sum() or 1)
    P /= float(np.abs(P).max()) * 1.25 or 1.0
    return P, float(e[:2].sum()), float(e[:3].sum())


def _vizinhos(C, ordem):
    """How many words have as nearest neighbour (in the full measured state) the previous or the next one of the list, and how
    many would by chance."""
    n = len(C)
    if ordem not in ('roda', 'linha') or n < 4:
        return None
    D = np.linalg.norm(C[:, None] - C[None], axis=2)
    np.fill_diagonal(D, np.inf)
    perto, k, acaso = D.argmin(1), 0, 0.0
    for i in range(n):
        viz = {(i - 1) % n, (i + 1) % n} if ordem == 'roda' else {j for j in (i - 1, i + 1) if 0 <= j < n}
        k += int(perto[i]) in viz
        acaso += len(viz) / (n - 1)
    return [int(k), n, round(acaso, 1)]


def r_conceitos(q):
    """Word groups measured on the model (data/<profile>/concepts/*.json): each word is the model's final state when it is
    about to say that word. Measuring needs the model running; this project only draws what was measured."""
    perfil = _qual(q.get('perfil') or '')
    gs = []
    for a in glob.glob(os.path.join(DADOS, perfil, 'concepts', '*.json')):
        g = _json(a)
        if g and len(g.get('palavras') or []) >= 3:
            gs.append(g)
    gs.sort(key=lambda g: (PRIMEIROS.index(g['id']) if g['id'] in PRIMEIROS else len(PRIMEIROS), g['id']))
    saida, tudo, donos = [], [], []
    for n, g in enumerate(gs):
        C = np.array([p['c'] for p in g['palavras']], np.float64)
        ordem = ORDEM.get(g['id'], g.get('ordem') or '')
        P, mostra, mostra3 = _plano(C)
        saida.append({'id': g['id'], 'nome': g['nome'], 'moldura': g.get('moldura', ''), 'quando': g.get('quando', ''), 'ordem': ordem,
                      'mostra': mostra, 'mostra3': mostra3, 'vizinhos': _vizinhos(C, ordem),
                      'pontos': [{'txt': p['txt'], 'resposta': p.get('resposta', ''), 'x': round(float(P[i, 0]), 4), 'y': round(float(P[i, 1]), 4),
                                  'z': round(float(P[i, 2]), 4)} for i, p in enumerate(g['palavras'])]})
        tudo += [p['c'] for p in g['palavras']]
        donos += [(n, p['txt'], p.get('resposta', '')) for p in g['palavras']]
    todos = None
    if len(gs) >= 2:
        P, mostra, mostra3 = _plano(np.array(tudo, np.float64))
        todos = {'id': 'todos', 'nome': 'All together', 'ordem': '', 'mostra': mostra, 'mostra3': mostra3, 'vizinhos': None, 'grupos': [g['nome'] for g in gs],
                 'pontos': [{'txt': t, 'resposta': r, 'g': n, 'x': round(float(P[i, 0]), 4), 'y': round(float(P[i, 1]), 4), 'z': round(float(P[i, 2]), 4)}
                            for i, (n, t, r) in enumerate(donos)]}
    return {'grupos': saida, 'todos': todos}


def _mapa(perfil):
    """Map of the whole model: each tensor is a point; near = similar character. (data or None, done, total)."""
    ts = _tensores(perfil)
    nomes = [n for n, t in ts.items() if _serve(t)]
    tem = [_tem(perfil, ts[n]['chave'] + '.npz') for n in nomes]
    if not nomes or not all(tem):
        return None, sum(tem), len(nomes)
    m = _MAPA.setdefault(perfil, {})
    k = (len(nomes), _PF[perfil][0], len(glob.glob(os.path.join(DADOS, perfil, 'cache', '*.npz'))))
    if m.get('chave') != k:
        A = []
        for n in nomes:
            z = _le(perfil, ts[n]['chave'] + '.npz')
            A.append(np.concatenate([_curva(z['el']), _curva(z['ec']), z['aq']]))
        A = np.array(A, np.float64)
        A = (A - A.mean(0)) / (A.std(0) + 1e-9)
        U, S, _ = np.linalg.svd(A, full_matrices=False)
        xy = U[:, :3] * S[:3]
        e = S ** 2 / ((S ** 2).sum() or 1)
        xy = xy - (xy.max(0) + xy.min(0)) / 2
        xy = xy / (float(np.abs(xy).max()) or 1.0)
        pontos, conta = [], {}
        for n, (x, y, z) in zip(nomes, xy):
            f, c = _fam(n)
            conta[f] = conta.get(f, 0) + 1
            pontos.append({'nome': n, 'fam': f, 'cam': c, 'x': round(float(x), 4), 'y': round(float(y), 4), 'z': round(float(z), 4)})
        m.update(chave=k, dados={'pontos': pontos, 'mostra': float(e[:2].sum()), 'mostra3': float(e[:3].sum()), 'familias': sorted(conta.items())})
    return m['dados'], len(nomes), len(nomes)


def _marca(perfil):
    return os.path.join(DADOS, perfil, 'computing.json')


def _calculo(perfil):
    """(running, error) of the computation of every tensor of this profile, which runs in another process (compute.py)."""
    f = _FILHOS.get(perfil)
    if f is not None and f.poll() is None:      # started here and still going, even if it has not written its mark yet
        return True, ''
    m = _json(_marca(perfil))
    if not m:
        return False, ''
    pid = int(m.get('pid') or 0)
    vivo = False
    if pid > 0 and f is None and os.name != 'nt':       # started outside this server (on Windows signal 0 would end the process, so it is not checked there)
        try:
            os.kill(pid, 0)
            vivo = True
        except OSError:
            vivo = False
    return (True, '') if vivo else (False, m.get('erro', ''))


def r_mapa(q):
    perfil = _qual(q.get('perfil') or '')
    rodando, erro = _calculo(perfil)            # before counting: if it ends in between, the count below is already complete
    dados, feitos, total = _mapa(perfil)
    if dados is None and q.get('calcular') and not rodando:
        if not any('arq' in t for t in _tensores(perfil).values()):
            pv.fim('The model file of this profile is not on this machine, so the missing tensors cannot be computed here.')
        _FILHOS[perfil] = subprocess.Popen([sys.executable, os.path.join(AQUI, 'compute.py'), 'run', perfil], cwd=AQUI,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rodando, erro = True, ''
    return dict(dados or {}, pronto=dados is not None, feitos=feitos, total=total, rodando=rodando, erro='' if dados is not None else erro)


def r_cores(q):
    """Colour presets of the page: {name: {l, l2, c, c2, f, q}}. With 'salvar' (name) and 'cores' it stores one."""
    arq = os.path.join(DADOS, 'colors.json')
    ps = _json(arq, {}) or {}
    nome = str(q.get('salvar') or '').strip()[:40]
    if nome:
        c = {k: str(v).lower() for k, v in (q.get('cores') or {}).items()
             if k in ('l', 'l2', 'c', 'c2', 'f', 'q') and re.fullmatch(r'#[0-9a-fA-F]{6}', str(v))}
        if len(c) < 6:
            pv.fim('Some colours are missing, the preset was not saved.')
        ps[nome] = c
        _grava(arq, ps)
    return {'presets': ps}


def adicionar(nome, arquivos, pid=''):
    """Registers a model: a name and its GGUF file(s). Returns the profile id."""
    nome = (nome or '').strip()
    pid = pid if pid in _perfis() else re.sub(r'[^a-z0-9._]+', '-', (pid or nome).lower()).strip('-.')
    if not nome or not pid:
        pv.fim('Give the model a name.')
    arquivos = [os.path.abspath(str(a)) for a in arquivos]
    for a in arquivos:
        if not a.endswith('.gguf') or not os.path.isfile(a):
            pv.fim(f'Not a GGUF file on disk: {a}')
    arq = os.path.join(DADOS, 'profiles.json')
    ps = _json(arq, {}) or {}
    ps[pid] = {'nome': nome, 'arquivos': arquivos}
    _grava(arq, ps)
    return pid


def _partes(arq):
    """All the files of a split GGUF (name-00001-of-00003.gguf), given any one of them."""
    m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', arq)
    return [f'{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf' for i in range(1, int(m.group(2)) + 1)] if m else [arq]


def r_pastas(q):
    """What the "Add model" window shows: the folders and the GGUF files of one folder of this machine. A split GGUF is one item."""
    pasta = q.get('pasta')
    if pasta == '' and os.name == 'nt':
        return {'pasta': '', 'acima': None, 'pastas': [[c + ':', c + ':\\'] for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if os.path.isdir(c + ':\\')], 'arquivos': []}
    pasta = os.path.abspath(os.path.expanduser('~' if pasta is None else str(pasta).strip().strip('"') or '/'))
    pastas, tam = [], {}
    try:
        with os.scandir(pasta) as it:
            for e in it:
                try:
                    if e.is_dir():
                        if not e.name.startswith(('.', '$')):
                            pastas.append([e.name, e.path])
                    elif e.name.endswith('.gguf'):
                        tam[e.name] = e.stat().st_size
                except OSError:
                    pass
    except OSError as e:
        pv.fim(f'This folder cannot be opened: {pasta} ({e.strerror or e})')
    arquivos = []
    for n in sorted(tam, key=str.lower):
        ps = _partes(n)
        if n == next((x for x in ps if x in tam), n):       # one line per model, even if some part is missing
            arquivos.append({'nome': n, 'arq': os.path.join(pasta, n), 'bytes': sum(tam.get(x, 0) for x in ps),
                             'partes': len(ps), 'faltam': sum(x not in tam for x in ps)})
    acima = os.path.dirname(pasta)
    return {'pasta': pasta, 'acima': acima if acima != pasta else ('' if os.name == 'nt' else None),
            'pastas': sorted(pastas, key=lambda x: x[0].lower()), 'arquivos': arquivos}


def r_adicionar(q):
    """Adds a model from the page. The file is checked first, so a wrong or half-downloaded file never becomes a profile."""
    a = str(q.get('arquivo') or '').strip().strip('"')
    if not a:
        pv.fim('Choose a GGUF file.')
    arqs = [os.path.abspath(x) for x in _partes(os.path.expanduser(a))]
    for i, x in _perfis().items():
        if x['arquivos'] == arqs:
            return {'perfil': i, 'nome': x['nome'], 'ja': True}
    faltam = [os.path.basename(x) for x in arqs if not os.path.isfile(x)]
    if faltam:
        pv.fim('File not found: ' + ', '.join(faltam[:3]) + (f' and {len(faltam) - 3} more' if len(faltam) > 3 else ''))
    desenha = 0
    for x in arqs:
        try:
            ts, total = pv.ler_gguf(x), os.path.getsize(x)
        except Exception:
            pv.fim(f'{os.path.basename(x)} could not be read. Is the download complete?')
        for t in ts.values():
            if _serve(t):
                e, b = pv.LEITURA[t['tipo']]
                if t['pos'] + -(-t['n'] // e) * b > total:
                    pv.fim(f'{os.path.basename(x)} is incomplete: the file ends before its last tensor.')
                desenha += 1
    if not desenha:
        pv.fim('This file has no tensor that can be drawn (two dimensions, at least 16 on each side, in a supported type).')
    nome = str(q.get('nome') or '').strip()[:80] or re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', os.path.basename(arqs[0]))
    base = re.sub(r'[^a-z0-9._]+', '-', nome.lower()).strip('-.') or 'model'
    pid, k = base, 2
    while pid in _perfis() or os.path.exists(os.path.join(DADOS, pid)):      # same name as another model: keep both
        pid, k = f'{base}-{k}', k + 1
    return {'perfil': adicionar(nome, arqs, pid), 'nome': nome, 'desenha': desenha}


SO_LOCAL = {'formas_pastas', 'formas_adicionar'}      # they show or use the disk of this machine: server.py only takes them from this machine
ROTAS = {'formas_pastas': r_pastas, 'formas_adicionar': r_adicionar, 'formas_estado': r_estado, 'formas_ver': r_ver, 'formas_conceitos': r_conceitos, 'formas_mapa': r_mapa, 'formas_cores': r_cores}
