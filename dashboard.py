"""Read-only loopback dashboard. No model loaded."""
import json, time, html, shutil
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from config import *
from data import records,dedup

PAGE="""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Panda V8 Training</title>
<style>body{font:15px system-ui;background:#111823;color:#e8edf5;margin:auto;max-width:1000px;padding:32px}h1{font-size:28px}small{color:#9aacc0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}.card{padding:20px;background:#1b2838;border:1px solid #36495d;border-radius:12px}strong{display:block;font-size:26px;color:#a7e7c9}table{border-collapse:collapse;width:100%;text-align:left}td,th{padding:8px;border-bottom:1px solid #36495d}canvas{width:100%;height:210px}pre{white-space:pre-wrap}button{padding:8px}</style>
<h1>Panda V8 · Training laboratory</h1><small>Local read-only monitoring · refreshes every 5 seconds</small>
<div class="grid" id="cards"></div><h2>Validation loss</h2><canvas id="plot" width="940" height="210"></canvas><small>Latest phase only · lower is better</small><h2>Recent checkpoints</h2><table><thead><tr><th>Phase</th><th>Step</th><th>Train loss</th><th>Validation</th><th>Best</th></tr></thead><tbody id="rows"></tbody></table><p id="err"></p>
<script>
async function refresh(){try{const r=await fetch('/status',{cache:'no-store'});if(!r.ok)throw Error('Status unavailable');const s=await r.json();const cards=document.querySelector('#cards');cards.replaceChildren();for(const [k,v] of Object.entries(s.summary)){let d=document.createElement('div');d.className='card';let label=document.createElement('small');label.textContent=k;let value=document.createElement('strong');value.textContent=v;d.append(label,value);cards.append(d)}const tbody=document.querySelector('#rows');tbody.replaceChildren();for(const row of s.logs.slice(-20).reverse()){const tr=document.createElement('tr');for(const v of [row.phase,row.step,row.loss.toFixed(4),row.validation.toFixed(4),row.best.toFixed(4)]){const td=document.createElement('td');td.textContent=v;tr.append(td)}tbody.append(tr)}const c=document.querySelector('#plot'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);const phase=s.logs.at(-1)?.phase;const vs=s.logs.filter(x=>x.phase===phase).map(x=>x.validation);if(vs.length){const lo=Math.min(...vs),hi=Math.max(...vs);ctx.fillStyle='#a7e7c9';ctx.fillText('min '+lo.toFixed(4)+' / max '+hi.toFixed(4),12,15);ctx.strokeStyle='#a7e7c9';ctx.lineWidth=2;ctx.beginPath();vs.forEach((v,i)=>{let x=15+i/Math.max(1,vs.length-1)*(c.width-30),y=30+(hi-v)/Math.max(.000001,hi-lo)*(c.height-50);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()}document.querySelector('#err').textContent=''}catch(e){document.querySelector('#err').textContent=String(e)}}refresh();setInterval(refresh,5000);
</script></html>"""

def status():
    rows=dedup(records(DATA)) if DRIVE.is_mount() else []
    logs=[]
    if DRIVE.is_mount() and LOG.exists():
        with LOG.open() as f:
            for line in f:
                try: logs.append(json.loads(line))
                except ValueError: pass
    return {"summary":{"Accepted examples":len(rows),"Exact verified":sum(r.get("quality")=="exact_verified" for r in rows),"Teacher (not fact-verified)":sum(r.get("quality")!="exact_verified" for r in rows),"External free GiB":round(shutil.disk_usage(DRIVE).free/1024**3,1) if DRIVE.is_mount() else "Disconnected","Student checkpoints":sum((CHECK/f"{p}_best.safetensors").exists() for p in ["pretrain","sft"])},"logs":logs[-500:]}
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=="/status": data=json.dumps(status()).encode(); kind="application/json"
        elif self.path=="/": data=PAGE.encode(); kind="text/html; charset=utf-8"
        else: self.send_error(404); return
        self.send_response(200); self.send_header("Content-Type",kind); self.send_header("Cache-Control","no-store"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
if __name__=="__main__":
    print("Panda V8 monitor: http://127.0.0.1:8788",flush=True)
    ThreadingHTTPServer(("127.0.0.1",8788),Handler).serve_forever()
