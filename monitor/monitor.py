"""Live status page for the Lambda runs, served on this Mac only: http://127.0.0.1:8787
    python3 monitor/monitor.py            (HOSTS / KEY below; nothing is installed on the servers)
Every 30 s it runs status.py on each server over ssh and keeps the latest snapshot; the page polls /api/status."""
import json, os, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOSTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hosts.json")   # {"label": "ip" or "local"}; not in git
HOSTS = json.loads(os.environ.get("WB_HOSTS", "{}")) or (json.load(open(HOSTS_FILE)) if os.path.exists(HOSTS_FILE) else {})
KEY = os.path.expanduser(os.environ.get("WB_KEY", "~/Desktop/Pinewheel/basic-lambda.pem"))
PORT, EVERY = int(os.environ.get("WB_PORT", 8787)), 30
BIND = os.environ.get("WB_BIND", "127.0.0.1")      # 0.0.0.0 on a server: then set WB_TOKEN, and open the page as /?t=<token>
TOKEN = os.environ.get("WB_TOKEN", "")
HERE = os.path.dirname(os.path.abspath(__file__))
state = {name: dict(ok=False, error="not polled yet") for name in HOSTS}


def poll(name, ip):
    while True:
        try:
            cmd = ["python3", "-"] if ip == "local" else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-i", KEY, f"ubuntu@{ip}", "python3", "-"]
            r = subprocess.run(cmd, stdin=open(f"{HERE}/status.py"), capture_output=True, text=True, timeout=90)
            state[name] = dict(ok=True, polled=time.time(), **json.loads(r.stdout)) if r.returncode == 0 else \
                dict(state[name], ok=False, error=(r.stderr or "no output")[-300:], polled=time.time())
        except Exception as e:      # keep the last good snapshot, mark it stale
            state[name] = dict(state[name], ok=False, error=str(e)[-300:], polled=time.time())
        time.sleep(EVERY)


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        if TOKEN and f"t={TOKEN}" not in self.path:
            self.send_response(404); self.end_headers(); return
        body, kind = (json.dumps(dict(now=time.time(), hosts=state)).encode(), "application/json") if self.path.startswith("/api/") \
            else (open(f"{HERE}/index.html", "rb").read(), "text/html; charset=utf-8")
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


for name, ip in HOSTS.items():
    threading.Thread(target=poll, args=(name, ip), daemon=True).start()
print(f"monitor on http://{BIND}:{PORT}", flush=True)
ThreadingHTTPServer((BIND, PORT), Page).serve_forever()
