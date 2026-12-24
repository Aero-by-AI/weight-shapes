#!/usr/bin/env python3
"""weight-shapes server: one page and a few JSON routes.

  python server.py                 -> http://127.0.0.1:8765
  python server.py --port 9000 --host 0.0.0.0
"""
import argparse
import ipaddress
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import shapes

AQUI = os.path.dirname(os.path.abspath(__file__))
PAGINAS = {'/': ('shapes.html', 'text/html; charset=utf-8'), '/shapes.html': ('shapes.html', 'text/html; charset=utf-8'),
           '/theme.css': ('theme.css', 'text/css; charset=utf-8')}


class Pedido(BaseHTTPRequestHandler):
    def _envia(self, codigo, corpo, tipo='application/json; charset=utf-8'):
        if not isinstance(corpo, bytes):
            corpo = json.dumps(corpo, ensure_ascii=False).encode()
        self.send_response(codigo)
        self.send_header('Content-Type', tipo)
        self.send_header('Content-Length', str(len(corpo)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(corpo)

    def _daqui(self):
        """True when the request comes from a page of this server opened on this same machine (not from another machine, nor from
        some other site open in the browser: those cannot send JSON here, and carry another name in Host)."""
        casa = (self.headers.get('Host') or '').rsplit(':', 1)[0].strip('[]').lower()
        ip = ipaddress.ip_address(self.client_address[0])
        return (getattr(ip, 'ipv4_mapped', None) or ip).is_loopback and casa in ('127.0.0.1', 'localhost', '::1') and \
            (self.headers.get('Content-Type') or '').split(';')[0].strip() == 'application/json'

    def _rota(self, q):
        nome = self.path.split('?')[0][len('/api/'):]
        if nome not in shapes.ROTAS:
            return self._envia(404, {'erro': 'unknown route'})
        if nome in shapes.SO_LOCAL and not self._daqui():
            return self._envia(403, {'erro': 'A model can only be added on the computer where weight-shapes is running (open it there as http://127.0.0.1).'})
        try:
            self._envia(200, shapes.ROTAS[nome](q))
        except SystemExit as e:
            self._envia(400, {'erro': getattr(e, 'msg', 'error')})
        except Exception as e:
            self._envia(500, {'erro': f'{type(e).__name__}: {e}'})

    def do_GET(self):
        caminho = self.path.split('?')[0]
        if caminho.startswith('/api/'):
            return self._rota({})
        if caminho not in PAGINAS:
            return self._envia(404, b'not found', 'text/plain')
        arq, tipo = PAGINAS[caminho]
        with open(os.path.join(AQUI, arq), 'rb') as f:        # read on every request: edit the page and just reload
            self._envia(200, f.read(), tipo)

    def do_POST(self):
        if not self.path.startswith('/api/'):
            return self._envia(404, b'not found', 'text/plain')
        try:
            q = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
        except ValueError:
            return self._envia(400, {'erro': 'the request body is not JSON'})
        self._rota(q if isinstance(q, dict) else {})

    def log_message(self, *a):
        pass


def main():
    p = argparse.ArgumentParser(description='weight-shapes: the shape of the weights of a language model')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    a = p.parse_args()
    print(f'weight-shapes on http://{a.host}:{a.port}')
    ThreadingHTTPServer((a.host, a.port), Pedido).serve_forever()


if __name__ == '__main__':
    main()
