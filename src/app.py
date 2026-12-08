"""
app.py -- LinguaBuddy web demo.

    python src/app.py            # then open http://127.0.0.1:5000
    ANTHROPIC_API_KEY=... python src/app.py   # LLM mode (natural replies + warm feedback)

Without an API key the app runs in OFFLINE mode: corrections still come from the
trained model, but replies and explanations are template-based. The page shows
which mode is active.

Features
  * English / Spanish feedback toggle (also changes the study tips).
  * Progress panel: counts the learner's mistakes by category, shows the most
    frequent ones and a study tip for the top one.
  * Unfamiliar words: the chatbot asks what the word means in English, then gives the
    Spanish spelling and fixes the sentence (/api/define). English words typed inside a
    Spanish sentence are translated automatically.
  * "Words to try": intermediate vocabulary for the topic of your last message.
  * Chat history, language and progress are saved in the browser (localStorage)
    so a refresh does not lose them; "Clear" resets everything. Nothing about a
    learner is stored on the server.
"""

import sys
from pathlib import Path

from flask import Flask, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chatbot import LANGS, LinguaBuddy, meta  # noqa: E402
import vocab  # noqa: E402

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
header{max-width:760px;margin:0 auto;padding:28px 20px 8px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{margin:0;font-size:28px;letter-spacing:-.5px}h1 span{color:var(--accent)}
.tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.badge{font:12px/1 system-ui,sans-serif;padding:6px 10px;border-radius:99px;border:1px solid var(--line);background:var(--card);color:var(--muted)}
.badge.llm{color:var(--ok);border-color:#bbf7d0;background:#f0fdf4}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:99px;overflow:hidden;background:var(--card)}
.seg button{padding:6px 12px;border:0;background:transparent;font:600 12px system-ui,sans-serif;color:var(--muted);cursor:pointer;border-radius:0}
.seg button[aria-pressed=true]{background:var(--accent);color:#fff}
.ghost{padding:6px 12px;border:1px solid var(--line);border-radius:99px;background:var(--card);color:var(--muted);font:12px system-ui,sans-serif;cursor:pointer}
.ghost:hover{background:#fff;color:var(--ink)}
main{max-width:760px;margin:0 auto;padding:0 20px 24px}
#chat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;min-height:300px;max-height:56vh;overflow:auto}
.turn{margin-bottom:18px}
.bubble{padding:10px 14px;border-radius:12px;max-width:88%;white-space:pre-wrap}
.user{background:var(--user);margin-left:auto}.bot{background:var(--bot)}
.who{font:11px system-ui,sans-serif;color:var(--muted);margin:0 0 3px 4px;text-transform:uppercase;letter-spacing:.06em}
.fix{margin:6px 0 0 auto;max-width:88%;font:14px/1.45 system-ui,sans-serif;background:#fff;border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:8px;padding:8px 12px}
.fix.good{border-left-color:var(--ok)}
.fix b{color:var(--ok)}.fix s{color:var(--bad)}
.fix ul{margin:6px 0 0;padding-left:18px;color:#374151}.fix p{margin:6px 0 0;color:#374151}
form{display:flex;gap:8px;margin-top:12px}
input{flex:1;padding:12px 14px;border-radius:10px;border:1px solid var(--line);font:16px Georgia,serif;background:#fff}
input:focus{outline:2px solid var(--accent);outline-offset:1px}
button.send{padding:0 20px;border:0;border-radius:10px;background:var(--accent);color:#fff;font:600 15px system-ui,sans-serif;cursor:pointer}
button.send:hover{background:var(--accent2)}button.send:disabled{opacity:.5;cursor:wait}
#progress{margin-top:14px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;font:14px/1.45 system-ui,sans-serif}
#progress h2{margin:0 0 6px;font:600 13px system-ui,sans-serif;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.stat{color:#374151;margin-bottom:8px}
.row{display:grid;grid-template-columns:140px 1fr 28px;gap:8px;align-items:center;margin:4px 0}
.bar{height:8px;border-radius:99px;background:#f1ebde;overflow:hidden}.bar i{display:block;height:100%;background:var(--accent)}
.tip{margin-top:10px;padding:8px 10px;background:#fff7ed;border-radius:8px;color:#7c2d12}
.ask{margin:8px 0 0 auto;max-width:88%;font:14px/1.4 system-ui,sans-serif;background:#fff7ed;border:1px solid #fed7aa;border-radius:8px;padding:8px 12px}
.ask .row2{display:flex;gap:6px;margin-top:6px;flex-wrap:wrap}
.ask input{flex:1;min-width:140px;padding:6px 10px;font:14px system-ui,sans-serif;border-radius:8px}
.ask button{padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:#fff;font:600 13px system-ui,sans-serif;cursor:pointer}
.ask button.fixb{background:var(--accent);color:#fff;border-color:var(--accent)}
.ask .nf{color:var(--bad);margin-top:4px}
.en{margin:4px 0 0 4px;max-width:88%;font:13px/1.4 system-ui,sans-serif;color:var(--muted)}
.words{margin-top:14px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;font:14px/1.45 system-ui,sans-serif}
.words h2{margin:0 0 8px;font:600 13px system-ui,sans-serif;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.words ul{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px}
.words li{padding:8px 10px;background:#fbf8f1;border:1px solid var(--line);border-radius:8px}
.words b{color:var(--accent2)}.words i{display:block;color:var(--muted);margin-top:2px;font-family:Georgia,serif}
.hint{font:13px system-ui,sans-serif;color:var(--muted);margin-top:10px}
@media(max-width:520px){.row{grid-template-columns:96px 1fr 24px}}
</style></head><body>
<header><h1>Lingua<span>Buddy</span></h1>
<div class="tools"><span id="mode" class="badge">…</span>
<span class="seg" role="group" aria-label="Feedback language"><button id="l-en" aria-pressed="true">EN</button><button id="l-es" aria-pressed="false">ES</button></span>
<button id="tr" class="ghost"></button><button id="clear" class="ghost"></button></div></header>
<main>
<div id="chat"></div>
<form id="f"><input id="m" autocomplete="off" autofocus><button id="send" class="send"></button></form>
<section id="progress" aria-live="polite"></section>
<section id="words" class="words"></section>
<p class="hint">Corrections come from a model trained on instructor corrections of real learner essays (COWS-L2H). It misses many errors and sometimes suggests edits a teacher would not; treat it as a study aid, not an authority. Your history is saved only in this browser.</p>
</main>
<script>
const KEY='linguabuddy.v2';
const UI={
 en:{ph:'Write in Spanish… (e.g. Yo soy muy cansado porque mi mama trabaja mucho)',send:'Send',clear:'Clear',sure:'Sure?',
  greet:'¡Hola! Soy LinguaBuddy. Escríbeme algo en español y te ayudo a corregirlo. ¿Cómo estás hoy?',you:'You',
  askq:'Not sure about “{w}”? Tell me what it means in English and I\\'ll check the Spanish spelling.',askph:'English word…',fixb:'Fix spelling',skip:'Skip',nf:'I don\\'t have that word yet. Try another English word or check a dictionary.',res:'Spanish for “{e}”',corr:'Corrected',inf:'(infinitive; conjugate it for your subject)',tr1:'English: on',tr0:'English: off',greeten:'Hi! I\\'m LinguaBuddy. Write something in Spanish and I\\'ll help you correct it. How are you today?',prog:'Your progress',words:'Words to try',msgs:'Messages',clean:'without corrections',none:'No mistakes tracked yet. Send a message!',tip:'Tip',
  llm:'LLM mode: natural replies',off:'Offline mode: template replies',err:'Something went wrong. Please try again.'},
 es:{ph:'Escribe en español… (p. ej. Yo soy muy cansado porque mi mama trabaja mucho)',send:'Enviar',clear:'Borrar',sure:'¿Seguro?',
  greet:'¡Hola! Soy LinguaBuddy. Escríbeme algo en español y te ayudo a corregirlo. ¿Cómo estás hoy?',you:'Tú',
  askq:'¿No estás seguro de “{w}”? Dime qué significa en inglés y reviso la ortografía en español.',askph:'Palabra en inglés…',fixb:'Corregir',skip:'Omitir',nf:'Aún no tengo esa palabra. Prueba otra palabra en inglés o consulta un diccionario.',res:'Español para “{e}”',corr:'Corregido',inf:'(infinitivo; conjúgalo según el sujeto)',tr1:'Inglés: sí',tr0:'Inglés: no',greeten:'Hi! I\\'m LinguaBuddy. Write something in Spanish and I\\'ll help you correct it. How are you today?',prog:'Tu progreso',words:'Palabras para probar',msgs:'Mensajes',clean:'sin correcciones',none:'Aún no hay errores registrados. ¡Escribe un mensaje!',tip:'Consejo',
  llm:'Modo LLM: respuestas naturales',off:'Modo sin conexión: respuestas con plantillas',err:'Algo salió mal. Inténtalo de nuevo.'}
};
let META=null, MODE='offline';
let S={lang:'en',turns:[],counts:{},total:0,clean:0,vocab:null,showEn:true};
try{const raw=localStorage.getItem(KEY);if(raw){const d=JSON.parse(raw);if(d&&Array.isArray(d.turns)){S=Object.assign(S,d)}}}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
const $=id=>document.getElementById(id);
const chat=$('chat'),f=$('f'),m=$('m'),btn=$('send');
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function enLine(t){return (S.showEn!==false&&t)?'<div class="en">🇬🇧 '+esc(t)+'</div>':''}
function turnHTML(t){
 let h='<div class="who" style="text-align:right">'+esc(UI[S.lang].you)+'</div><div class="bubble user">'+esc(t.text)+'</div>';
 const d=t.d;
 if(d.changed){
  let body='';
  if(d.mode==='llm'&&d.feedback) body='<p>'+esc(d.feedback)+'</p>';
  else if(d.notes&&d.notes.length) body='<ul>'+d.notes.map(n=>'<li>'+esc(n)+'</li>').join('')+'</ul>';
  h+='<div class="fix"><s>'+esc(t.text)+'</s><br><b>'+esc(d.corrected)+'</b>'+body+'</div>';
 } else h+='<div class="fix good">✓ '+esc(d.feedback||'')+'</div>';
 const u=UI[S.lang],idx=S.turns.indexOf(t);
 (t.res||[]).forEach(r=>{
  h+='<div class="fix good">✓ '+esc(u.res.replace('{e}',r.english))+': <b>'+esc(r.display)+'</b>'+(r.is_verb?' <small>'+esc(u.inf)+'</small>':'')+
   (r.example?'<br><i>'+esc(r.example)+'</i>':'')+(r.replaced?'<br>'+esc(u.corr)+': <b>'+esc(r.corrected)+'</b>':'')+'</div>';
 });
 const done=new Set((t.res||[]).map(r=>r.word.toLowerCase()).concat((t.skipped||[]).map(w=>w.toLowerCase())));
 (d.unknown||[]).filter(w=>!done.has(w.toLowerCase())).forEach(w=>{
  h+='<div class="ask" data-idx="'+idx+'" data-word="'+esc(w)+'"><div>'+esc(u.askq.replace('{w}',w))+'</div><div class="row2"><input placeholder="'+esc(u.askph)+'" autocomplete="off"><button class="fixb">'+esc(u.fixb)+'</button><button class="skipb">'+esc(u.skip)+'</button></div></div>';
 });
 h+='<div class="who" style="margin-top:10px">LinguaBuddy</div><div class="bubble bot">'+esc(d.reply)+'</div>'+enLine(d.reply_en);
 return h;
}
function add(html){const d=document.createElement('div');d.className='turn';d.innerHTML=html;chat.appendChild(d);chat.scrollTop=chat.scrollHeight}
function renderChat(){
 chat.innerHTML='';
 add('<div class="who">LinguaBuddy</div><div class="bubble bot">'+esc(UI[S.lang].greet)+'</div>'+enLine(UI[S.lang].greeten));
 S.turns.forEach(t=>add(turnHTML(t)));
}
function renderProgress(){
 const u=UI[S.lang],box=$('progress');
 let h='<h2>'+esc(u.prog)+'</h2>';
 const entries=Object.entries(S.counts).sort((a,b)=>b[1]-a[1]);
 if(!S.total||!entries.length){
  h+='<div class="stat">'+(S.total?esc(u.msgs)+': '+S.total+' · '+S.clean+' '+esc(u.clean):esc(u.none))+'</div>';
 } else {
  const pct=Math.round(100*S.clean/S.total),max=entries[0][1];
  h+='<div class="stat">'+esc(u.msgs)+': '+S.total+' · '+S.clean+' '+esc(u.clean)+' ('+pct+'%)</div>';
  entries.slice(0,5).forEach(([c,n])=>{
   const label=(META&&META.labels[S.lang][c])||c;
   h+='<div class="row"><span>'+esc(label)+'</span><span class="bar"><i style="width:'+Math.round(100*n/max)+'%"></i></span><span>'+n+'</span></div>';
  });
  const tip=META&&META.tips[S.lang][entries[0][0]];
  if(tip) h+='<div class="tip"><b>'+esc(u.tip)+':</b> '+esc(tip)+'</div>';
 }
 box.innerHTML=h;
}
function renderWords(){
 const v=S.vocab,box=$('words');
 if(!v||!v.words||!v.words.length){box.style.display='none';return}
 box.style.display='';
 box.innerHTML='<h2>'+esc(UI[S.lang].words)+' · '+esc((v.label&&v.label[S.lang])||'')+'</h2><ul>'+
  v.words.map(w=>'<li><b>'+esc(w.es)+'</b> — '+esc(w.en)+'<i>'+esc(w.example)+'</i></li>').join('')+'</ul>';
}
function loadVocab(){
 fetch('/api/vocab').then(r=>r.json()).then(v=>{if(!S.vocab){S.vocab=v;renderWords()}}).catch(()=>{});
}
function applyLang(){
 const u=UI[S.lang];
 m.placeholder=u.ph;btn.textContent=u.send;$('clear').textContent=u.clear;$('tr').textContent=S.showEn!==false?u.tr1:u.tr0;
 $('l-en').setAttribute('aria-pressed',S.lang==='en');$('l-es').setAttribute('aria-pressed',S.lang==='es');
 $('mode').textContent=MODE==='llm'?u.llm:u.off;$('mode').className='badge '+(MODE==='llm'?'llm':'');
 renderChat();renderProgress();renderWords();
}
['en','es'].forEach(l=>$('l-'+l).addEventListener('click',()=>{S.lang=l;save();applyLang()}));
$('tr').addEventListener('click',()=>{S.showEn=S.showEn===false;save();applyLang()});
let armed=null;
$('clear').addEventListener('click',()=>{
 const b=$('clear');
 if(!armed){b.textContent=UI[S.lang].sure;armed=setTimeout(()=>{armed=null;b.textContent=UI[S.lang].clear},3000);return}
 clearTimeout(armed);armed=null;S={lang:S.lang,showEn:S.showEn,turns:[],counts:{},total:0,clean:0,vocab:null};save();applyLang();loadVocab();
});
function redrawTurn(el,t){el.innerHTML=turnHTML(t);chat.scrollTop=Math.min(chat.scrollTop,chat.scrollHeight)}
async function resolveAsk(box){
 const idx=+box.dataset.idx,t=S.turns[idx],el=box.closest('.turn'),word=box.dataset.word;
 const english=box.querySelector('input').value.trim();if(!english||!t)return;
 try{
  const r=await fetch('/api/define',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sentence:t.d.corrected,word,english})});
  const d=await r.json();
  if(!d.found){let n=box.querySelector('.nf');if(!n){n=document.createElement('div');n.className='nf';box.appendChild(n)}n.textContent=UI[S.lang].nf;return}
  (t.res=t.res||[]).push(d);if(d.replaced)t.d.corrected=d.corrected;
  S.counts.spelling=(S.counts.spelling||0)+1;save();redrawTurn(el,t);renderProgress();
 }catch(e){}
}
chat.addEventListener('click',e=>{
 const box=e.target.closest('.ask');if(!box)return;
 if(e.target.classList.contains('fixb'))resolveAsk(box);
 if(e.target.classList.contains('skipb')){const t=S.turns[+box.dataset.idx];(t.skipped=t.skipped||[]).push(box.dataset.word);save();redrawTurn(box.closest('.turn'),t)}
});
chat.addEventListener('keydown',e=>{if(e.key==='Enter'&&e.target.closest('.ask')){e.preventDefault();resolveAsk(e.target.closest('.ask'))}});
f.addEventListener('submit',async e=>{
 e.preventDefault();const text=m.value.trim();if(!text)return;
 m.value='';btn.disabled=true;
 const history=S.turns.slice(-6).map(t=>({user:t.text,reply:t.d.reply}));
 try{
  const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text,history,lang:S.lang})});
  if(!r.ok) throw new Error('http '+r.status);
  const d=await r.json();
  const t={text,d:{reply:d.reply,feedback:d.feedback,notes:d.notes,corrected:d.corrected,changed:d.changed,mode:d.mode,unknown:d.unknown||[],reply_en:d.reply_en||''}};
  S.turns.push(t);let shifted=false;if(S.turns.length>50){S.turns.shift();shifted=true}
  S.total++;if(!d.changed)S.clean++;if(d.vocab)S.vocab=d.vocab;
  (d.edits||[]).forEach(ed=>{S.counts[ed.category]=(S.counts[ed.category]||0)+1});
  save();if(shifted)renderChat();else add(turnHTML(t));renderProgress();renderWords();
 }catch(err){add('<div class="fix">'+esc(UI[S.lang].err)+'</div>')}
 btn.disabled=false;m.focus();
});
Promise.all([fetch('/api/status').then(r=>r.json()),fetch('/api/meta').then(r=>r.json())])
 .then(([s,mt])=>{MODE=s.mode;META=mt;applyLang()}).catch(()=>applyLang());
applyLang();loadVocab();
</script></body></html>"""


@app.get("/")
def index():
    return PAGE


@app.get("/api/status")
def status():
    return jsonify({"mode": get_bot().mode})


@app.get("/api/meta")
def api_meta():
    return jsonify(meta())


@app.get("/api/vocab")
def api_vocab():
    """Words for a topic: /api/vocab?q=mi familia; without q, the word set of the day."""
    return jsonify(vocab.suggest((request.args.get("q") or "")[:200]))


@app.post("/api/define")
def api_define():
    """The learner says what an unfamiliar word means in English; return the Spanish spelling."""
    data = request.get_json(silent=True) or {}
    sentence, word, english = (data.get(k) for k in ("sentence", "word", "english"))
    if not all(isinstance(x, str) and x.strip() for x in (sentence, word, english)):
        return jsonify({"error": "sentence, word and english are required"}), 400
    return jsonify(get_bot().define(sentence[:1000], word[:60], english[:60]))


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "")
    message = message.strip() if isinstance(message, str) else ""
    if not message:
        return jsonify({"error": "empty message"}), 400
    message = message[:1000]  # keep requests small
    lang = data.get("lang")
    lang = lang if lang in LANGS else None   # unknown values fall back to the default
    history = data.get("history") or []
    if not isinstance(history, list):
        history = []
    history = [h for h in history if isinstance(h, dict) and "user" in h and "reply" in h][-6:]
    return jsonify(get_bot().respond(message, history, lang))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
