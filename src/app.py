"""
app.py -- LinguaBuddy web demo.

    python src/app.py            # then open http://127.0.0.1:5000
    ANTHROPIC_API_KEY=... python src/app.py   # LLM mode (natural replies + warm feedback)

Without an API key the app runs in OFFLINE mode: corrections still come from the
trained model, but replies and explanations are template-based. The page shows
which mode is active.
"""

import sys
from pathlib import Path

from flask import Flask, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chatbot import LinguaBuddy  # noqa: E402

app = Flask(__name__)
bot = None


def get_bot():
    global bot
    if bot is None:
        bot = LinguaBuddy()
    return bot


PAGE = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LinguaBuddy</title>
<style>
:root{--bg:#f4f1ea;--card:#fffdf8;--ink:#1f2933;--muted:#6b7280;--accent:#c2410c;--accent2:#9a3412;
--ok:#166534;--bad:#b91c1c;--line:#e7e0d2;--user:#fde7d0;--bot:#eef2f1}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Georgia,'Times New Roman',serif}
header{max-width:760px;margin:0 auto;padding:28px 20px 8px;display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{margin:0;font-size:28px;letter-spacing:-.5px}h1 span{color:var(--accent)}
.badge{font:12px/1 system-ui,sans-serif;padding:6px 10px;border-radius:99px;border:1px solid var(--line);background:var(--card);color:var(--muted)}
.badge.llm{color:var(--ok);border-color:#bbf7d0;background:#f0fdf4}
main{max-width:760px;margin:0 auto;padding:0 20px 24px}
#chat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;min-height:360px;max-height:62vh;overflow:auto}
.turn{margin-bottom:18px}
.bubble{padding:10px 14px;border-radius:12px;max-width:88%;white-space:pre-wrap}
.user{background:var(--user);margin-left:auto}.bot{background:var(--bot)}
.who{font:11px system-ui,sans-serif;color:var(--muted);margin:0 0 3px 4px;text-transform:uppercase;letter-spacing:.06em}
.fix{margin:6px 0 0 auto;max-width:88%;font:14px/1.45 system-ui,sans-serif;background:#fff;border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:8px;padding:8px 12px}
.fix.good{border-left-color:var(--ok)}
.fix b{color:var(--ok)}.fix s{color:var(--bad)}
.fix ul{margin:6px 0 0;padding-left:18px;color:#374151}
form{display:flex;gap:8px;margin-top:12px}
input{flex:1;padding:12px 14px;border-radius:10px;border:1px solid var(--line);font:16px Georgia,serif;background:#fff}
input:focus{outline:2px solid var(--accent);outline-offset:1px}
button{padding:0 20px;border:0;border-radius:10px;background:var(--accent);color:#fff;font:600 15px system-ui,sans-serif;cursor:pointer}
button:hover{background:var(--accent2)}button:disabled{opacity:.5;cursor:wait}
.hint{font:13px system-ui,sans-serif;color:var(--muted);margin-top:10px}
</style></head><body>
<header><h1>Lingua<span>Buddy</span></h1><span id="mode" class="badge">loading…</span></header>
<main>
<div id="chat"></div>
<form id="f"><input id="m" autocomplete="off" placeholder="Escribe en español… (ej: Yo soy muy cansado porque mi mama trabaja mucho)" autofocus>
<button id="send">Enviar</button></form>
<p class="hint">Corrections come from a model trained on instructor corrections of real learner essays (COWS-L2H). It misses many errors and sometimes suggests edits a teacher would not; treat it as a study aid, not an authority.</p>
</main>
<script>
const chat=document.getElementById('chat'),f=document.getElementById('f'),m=document.getElementById('m'),btn=document.getElementById('send');
const history=[];
const esc=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function add(html){const d=document.createElement('div');d.className='turn';d.innerHTML=html;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;return d}
fetch('/api/status').then(r=>r.json()).then(s=>{const b=document.getElementById('mode');
 b.textContent=s.mode==='llm'?'LLM mode: natural replies':'Offline mode: template replies';b.className='badge '+(s.mode==='llm'?'llm':'')});
add('<div class="who">LinguaBuddy</div><div class="bubble bot">¡Hola! Soy LinguaBuddy. Escríbeme algo en español y te ayudo a corregirlo. ¿Cómo estás hoy?</div>');
f.addEventListener('submit',async e=>{e.preventDefault();const text=m.value.trim();if(!text)return;
 m.value='';btn.disabled=true;
 add('<div class="who" style="text-align:right">Tú</div><div class="bubble user">'+esc(text)+'</div>');
 try{const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text,history})});
  const d=await r.json();
  let fix;
  if(d.changed){fix='<div class="fix"><s>'+esc(text)+'</s><br><b>'+esc(d.corrected)+'</b>'+
    (d.feedback?'<ul><li>'+esc(d.feedback).replace(/\\n/g,'</li><li>')+'</li></ul>':'')+'</div>'}
  else{fix='<div class="fix good">✓ '+esc(d.feedback||'No corrections needed.')+'</div>'}
  add(fix+'<div class="who" style="margin-top:10px">LinguaBuddy</div><div class="bubble bot">'+esc(d.reply)+'</div>');
  history.push({user:text,reply:d.reply});
 }catch(err){add('<div class="fix">Something went wrong. Please try again.</div>')}
 btn.disabled=false;m.focus()});
</script></body></html>"""


@app.get("/")
def index():
    return PAGE


@app.get("/api/status")
def status():
    return jsonify({"mode": get_bot().mode})


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "empty message"}), 400
    message = message[:1000]  # keep requests small
    history = data.get("history") or []
    if not isinstance(history, list):
        history = []
    history = [h for h in history if isinstance(h, dict) and "user" in h and "reply" in h][-6:]
    return jsonify(get_bot().respond(message, history))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
