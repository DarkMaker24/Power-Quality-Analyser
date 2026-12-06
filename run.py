from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import webbrowser
import sys
from classifier import predict
from engine import analyze, demo, read_capture

class Lab(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path!='/':
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type','text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(Path(__file__).with_name('lab.html').read_bytes())

    def do_POST(self):
        try:
            if self.path!='/analyze': raise ValueError("Unknown endpoint.")
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=4_000_000: raise ValueError("Capture must fit within 4 MB.")
            p=json.loads(self.rfile.read(size))
            if 'csv' in p:
                data=read_capture(p['csv'],float(p['offset']),float(p['gain']),float(p['max']))
            else:
                if p['mode'] not in ('Normal','Sag','Swell','Interruption','Harmonics','Mixed'): raise ValueError('Unknown scenario.')
                data=demo(p['mode'])
            result=analyze(*data,float(p['nominal']),int(p['base']))
            result["classifier"]=predict(result)
            body=json.dumps(result,allow_nan=False).encode()
            status=200
        except (KeyError,TypeError,ValueError,OverflowError) as exc:
            body=json.dumps(dict(error=str(exc))).encode()
            status=400
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.end_headers()
        self.wfile.write(body)

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',8765),Lab)
    print('PhaseLab at http://127.0.0.1:8765',flush=True)
    if '--no-browser' not in sys.argv: webbrowser.open('http://127.0.0.1:8765')
    server.serve_forever()
