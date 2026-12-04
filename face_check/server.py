"""Local upload server for the face visibility checker."""
import json
import tempfile
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from face_check import Models, analyse

ROOT = Path(__file__).resolve().parent.parent
MAX_IMAGE_BYTES = 15 * 1024 * 1024
models = None


class Handler(BaseHTTPRequestHandler):
    def send_data(self, status, content_type, body):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, data):
        self.send_data(status, 'application/json', json.dumps(data).encode())

    def do_GET(self):
        paths = {'/': ('index.html', 'text/html; charset=utf-8'),
                 '/uploadImg.js': ('uploadImg.js', 'text/javascript; charset=utf-8'),
                 '/style.css': ('style.css', 'text/css; charset=utf-8')}
        entry = paths.get(urlsplit(self.path).path)
        if not entry:
            self.send_error(404)
            return
        self.send_data(200, entry[1], (ROOT / entry[0]).read_bytes())

    def do_POST(self):
        global models
        if urlsplit(self.path).path != '/check':
            self.send_error(404)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            self.send_json(400, {'error': 'Invalid image size.'})
            return
        if length <= 0 or length > MAX_IMAGE_BYTES:
            self.send_json(400, {'error': 'Choose an image smaller than 15 MB.'})
            return
        try:
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError('The image upload was incomplete.')
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'upload'
                path.write_bytes(data)
                if models is None:
                    models = Models()
                result = asdict(analyse(models, path))
            result.pop('image', None)
            if result.get('error'):
                self.send_json(400, {'error': 'Could not read that image. Try a JPG or PNG.'})
                return
            self.send_json(200, result)
        except Exception as error:
            print(f'Face check failed: {error}', flush=True)
            self.send_json(500, {'error': 'The face check could not run. Check the server terminal for details.'})


if __name__ == '__main__':
    server = HTTPServer(('127.0.0.1', 8000), Handler)
    print('Open http://127.0.0.1:8000', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if models is not None:
            models.landmarker.close()
