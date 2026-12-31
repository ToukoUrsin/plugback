"""A small web server for the page on this computer only: python3 page/serve.py FOLDER [port]

It listens on 127.0.0.1 and sends the gzip copies and long caching for everything except the page itself. --plain: like a simple static host, no headers of
our own and no gzip copies; --under NAME: the folder appears under /NAME/, everything else is not found."""
import functools
import http.server
import os
import sys

TYPES = {'.wasm': 'application/wasm', '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json', '.zip': 'application/zip', '.zipgz': 'application/octet-stream', '.whl': 'application/zip', '.woff2': 'font/woff2',
         '.css': 'text/css; charset=utf-8', '.html': 'text/html; charset=utf-8', '.txt': 'text/plain; charset=utf-8', '': 'text/plain; charset=utf-8'}
OWN = ('/', '/index.html')


UNDER = sys.argv[sys.argv.index('--under') + 1].strip('/') if '--under' in sys.argv else ''


class Handler(http.server.SimpleHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    extensions_map = TYPES

    def send_head(self):
        if UNDER:
            if not self.path.startswith('/' + UNDER + '/'):
                self.zipped = False
                self.send_error(404)
                return None
            self.path = self.path[len(UNDER) + 1:]
        p = self.translate_path(self.path)
        self.zipped = '--plain' not in sys.argv and os.path.isfile(p + '.gz') and 'gzip' in self.headers.get('Accept-Encoding', '')
        if self.path.split('?')[0] == '/':
            self.zipped = False
        if self.zipped:
            f = open(p + '.gz', 'rb')
            self.send_response(200)
            self.send_header('Content-Type', self.guess_type(p))
            self.send_header('Content-Encoding', 'gzip')
            self.send_header('Content-Length', str(os.fstat(f.fileno()).st_size))
            self.end_headers()
            return f
        return super().send_head()

    def end_headers(self):
        if '--plain' in sys.argv:
            return super().end_headers()
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; worker-src 'self'; font-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'")
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cache-Control', 'no-cache' if self.path.split('?')[0] in OWN else 'public, max-age=31536000, immutable')
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    port = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8765
    s = http.server.ThreadingHTTPServer(('127.0.0.1', port), functools.partial(Handler, directory=sys.argv[1]))
    print('http://127.0.0.1:%d/%s' % (s.server_address[1], UNDER + '/' if UNDER else ''), flush=True)
    s.serve_forever()
