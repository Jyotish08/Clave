#!/usr/bin/env python3
"""Small chat app for Munito and OpenAI. Run: python ai_chat.py  (Python 3.8+)"""
import io, json, os, threading, time, urllib.request, urllib.error, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8766
BASE = {"munito": os.environ.get("MUNITO_BASE", "https://api.munito.ai/inference/v1"),
        "openai": os.environ.get("OPENAI_BASE", "https://api.openai.com/v1"),
        "google": os.environ.get("GOOGLE_BASE", "https://generativelanguage.googleapis.com/v1beta/openai")}
KEYFILE = os.path.join(os.path.expanduser("~"), ".ai_chat_keys.json")
LEDGER = os.path.join(os.path.expanduser("~"), ".ai_chat_usage.json")

# OpenAI shared-data free groups (Tier 1-2). Only these models can be sent.
# Check the list on your OpenAI data sharing page; it changes.
GROUPS = {
    "big": (250_000, ["gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-5.6-sol",
                      "gpt-5.5-2026-04-23", "gpt-5.4-2026-03-05"]),
    "small": (2_500_000, ["gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.4-mini-2026-03-17",
                          "gpt-5.4-nano-2026-03-17"]),
}
lock = threading.Lock()
current = {}  # key that worked last, per provider

def saved_keys():
    if not os.path.exists(KEYFILE):
        return {}
    with open(KEYFILE) as f:
        return json.load(f)

def today():
    return time.strftime("%Y-%m-%d", time.gmtime())  # limits reset at 00:00 UTC

def load():
    if not os.path.exists(LEDGER):
        return {"day": today(), "big": 0, "small": 0}
    with open(LEDGER) as f:  # a damaged file raises, so nothing is sent
        d = json.load(f)
    return d if d["day"] == today() else {"day": today(), "big": 0, "small": 0}

def add(group, tokens, day):
    with lock:
        d = load()
        if d["day"] == day:
            d[group] = max(0, d[group] + tokens)
            with open(LEDGER, "w") as f:
                json.dump(d, f)

def reserve(group, cap, body):
    """Hold the worst-case cost before sending, so the cap cannot be passed."""
    # one token is at least one byte, so bytes overestimate the input
    need_in = len(json.dumps(body["messages"], ensure_ascii=False).encode()) + 100
    with lock:
        d = load()
        room = cap - d[group] - need_in
        out = min(body["max_completion_tokens"], room)
        if out < 500:
            return None
        body["max_completion_tokens"] = out
        d[group] += need_in + out
        with open(LEDGER, "w") as f:
            json.dump(d, f)
    return need_in + out, d["day"]

PAGE = r"""<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>AI chat</title>
<style>
:root{color-scheme:light dark;--bg:#f6f8f7;--side:#eaf0ed;--fg:#14211d;--line:#cbd5d1;--me:#dfeae5;--go:#0b6b50}
@media(prefers-color-scheme:dark){:root{--bg:#101815;--side:#0b110f;--fg:#e4ece9;--line:#2c3b35;--me:#1c2b25;--go:#4cc29c}}
*{box-sizing:border-box}body{margin:0;display:flex;height:100vh;height:100dvh;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif}
button,select,input,textarea{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:.35rem .6rem}
button{cursor:pointer}:focus-visible{outline:2px solid var(--go)}
aside{width:260px;flex:none;display:flex;flex-direction:column;gap:.5rem;padding:.75rem;background:var(--side);border-right:1px solid var(--line)}
#list{flex:1;overflow:auto}#list button{display:block;width:100%;height:2.2rem;text-align:left;border:0;background:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#list button.on{background:var(--me)}
body.shut aside{display:none}
main{flex:1;min-width:0;display:flex;flex-direction:column}
#top{padding:.6rem}#log{flex:1;overflow:auto}
.m,#box,h1,#s{width:min(46rem,100% - 2rem);margin-inline:auto}
.m{white-space:pre-wrap;overflow-wrap:anywhere;padding:.6rem .2rem;margin-block:.4rem}
.user{background:var(--me);padding-inline:.9rem;border-radius:14px}
h1{font:400 2rem/1.2 Georgia,serif;text-align:center;margin-bottom:1.5rem}
main.empty{justify-content:center}main.empty #log{flex:none}main:not(.empty) h1{display:none}
#box{border:1px solid var(--line);border-radius:18px;padding:.6rem}
#t{width:100%;border:0;resize:none;max-height:12rem;outline:0}
#bar{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center}
#md{max-width:14rem}#mx{width:6rem}#b{margin-left:auto;border-color:var(--go)}
#s{font-size:.82rem;opacity:.75;padding:.4rem 0}
dialog{width:min(30rem,92vw);background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:14px}
dialog textarea,dialog input{width:100%}
@media(max-width:700px){aside{position:fixed;inset:0 auto 0 0;z-index:2}}
</style>
<aside><button id="n">New chat</button><div id="list"></div><button id="open">Keys and limits</button></aside>
<main><div id="top"><button id="menu" aria-label="Show or hide chats">☰</button></div>
<div id="log" aria-live="polite"></div><h1>What are we working on?</h1>
<div id="box"><textarea id="t" rows="2" placeholder="Ask anything" aria-label="Message"></textarea>
<div id="bar"><select id="p" aria-label="Provider"><option value="munito">Munito</option><option value="openai">OpenAI</option><option value="google">Google AI Studio</option></select>
<select id="md" aria-label="Model"></select>
<select id="re" aria-label="Reasoning"><option value="">Reasoning: default</option><option>none</option><option>minimal</option><option>low</option><option>medium</option><option>high</option><option>xhigh</option></select>
<input id="mx" type="number" value="8000" title="Max reply tokens" aria-label="Max reply tokens"><button id="b">Send</button></div></div>
<div id="s"></div></main>
<dialog id="dlg"><p>Keys are saved on this computer. Enter one per line. Leave a box empty to keep what is saved.</p>
<p>Munito <small id="have_munito"></small><textarea id="k_munito" rows="2"></textarea></p>
<p>OpenAI <small id="have_openai"></small><input id="k_openai" type="password"></p>
<p>Google AI Studio <small id="have_google"></small><textarea id="k_google" rows="2"></textarea></p>
<p>OpenAI daily cap, large models<input id="big" type="number" value="240000"></p>
<p>OpenAI daily cap, small models<input id="small" type="number" value="2400000"></p>
<button id="save">Save</button> <button id="wipe">Delete saved keys</button> <button id="close">Close</button></dialog>
<script>
const $=id=>document.getElementById(id),P=['munito','openai','google'];
const get=(k,d)=>{try{return JSON.parse(localStorage.getItem(k))??d}catch{return d}};
const put=(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v))}catch{say('Browser storage is full.')}};
const say=x=>$('s').textContent=x;
let chats=get('chats',[]),cur=null,ctl=null;
const prefs=get('prefs',{});['p','re','mx','big','small'].forEach(i=>{if(prefs[i])$(i).value=prefs[i]});
const keep=()=>{['p','re','mx','big','small'].forEach(i=>prefs[i]=$(i).value);prefs['md_'+$('p').value]=$('md').value;put('prefs',prefs)};
const post=(u,b,signal)=>fetch(u,{method:'POST',signal,headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
function bubble(role,text){const d=document.createElement('div');d.className='m '+role;d.textContent=text;$('log').append(d);d.scrollIntoView(false);return d}
function draw(){
  $('log').replaceChildren();(cur?.m||[]).forEach(m=>bubble(m.role,m.content));
  document.querySelector('main').classList.toggle('empty',!cur);
  $('list').replaceChildren(...chats.map(c=>{const b=document.createElement('button');b.textContent=c.title;b.title=c.title;b.className=c===cur?'on':'';b.onclick=()=>show(c);return b}))
}
function show(c){if(ctl)ctl.abort();cur=c;say('');draw()}
async function models(){
  $('md').replaceChildren();const p=$('p').value,r=await post('/api/models',{provider:p}),x=await r.text();
  if(!r.ok)return say('Could not load models: '+r.status+' '+x.slice(0,200));
  $('md').replaceChildren(...JSON.parse(x).data.map(m=>new Option(m.id.replace('models/',''))));
  const last=prefs['md_'+p];if(last&&[...$('md').options].some(o=>o.value==last))$('md').value=last;say('')
}
async function keys(body){
  const x=await(await post('/api/keys',body||{})).json();
  P.forEach(p=>$('have_'+p).textContent=x[p].length?'Saved: '+x[p].join(', '):'Not saved')
}
async function send(){
  if(ctl){ctl.abort();return}
  const text=$('t').value.trim();if(!text||!$('md').value)return say('Choose a model and type a message. Add keys under Keys and limits.');
  keep();$('t').value='';$('t').style.height='';
  if(!cur){cur={title:text.slice(0,60),m:[]};chats.unshift(cur)}
  const chat=cur;chat.m.push({role:'user',content:text});draw();
  const out=bubble('assistant','...'),mine=ctl=new AbortController();let reply='',buf='';$('b').textContent='Stop';
  try{
    const r=await post('/api/chat',{provider:$('p').value,model:$('md').value,messages:chat.m,effort:$('re').value,max:+$('mx').value||8000,cap:{big:+$('big').value,small:+$('small').value}},mine.signal);
    if(!r.ok)throw Error(r.status+' '+await r.text());
    const note=r.headers.get('X-Note')||'';say(note);
    const rd=r.body.getReader(),dec=new TextDecoder();
    for(;;){const{value,done}=await rd.read();if(done)break;
      buf+=dec.decode(value,{stream:true});const lines=buf.split('\n');buf=lines.pop();
      for(const l of lines){if(!l.startsWith('data:')||l.includes('[DONE]'))continue;
        const j=JSON.parse(l.slice(5)),c=j.choices?.[0]||{};
        if(c.delta?.content){reply+=c.delta.content;out.textContent=reply;out.scrollIntoView(false)}
        if(c.finish_reason=='length')say('Reply cut off at the token limit.');
        else if(j.usage)say((note?note+'. ':'')+'This reply: '+j.usage.total_tokens+' tokens')}}
    if(!reply)out.textContent='No text came back.';
  }catch(e){if(e.name!='AbortError')out.textContent='Request failed: '+e.message}
  if(reply)chat.m.push({role:'assistant',content:reply});
  else{chat.m.pop();if(!chat.m.length){chats.splice(chats.indexOf(chat),1);if(cur===chat)cur=null}$('t').value=text}
  put('chats',chats);if(ctl===mine){ctl=null;$('b').textContent='Send'}
}
$('b').onclick=send;$('n').onclick=()=>show(null);
$('p').onchange=()=>{put('prefs',Object.assign(prefs,{p:$('p').value}));models()};
$('md').onchange=keep;
$('menu').onclick=()=>document.body.classList.toggle('shut');
$('open').onclick=()=>$('dlg').showModal();$('close').onclick=()=>$('dlg').close();
$('save').onclick=async()=>{const b={};P.forEach(p=>{const v=$('k_'+p).value.split('\n').map(x=>x.trim()).filter(Boolean);if(v.length)b[p]=v;$('k_'+p).value=''});await keys({set:b});keep();$('dlg').close();models()};
$('wipe').onclick=async()=>{await keys({set:{munito:[],openai:[],google:[]}});models()};
$('t').oninput=()=>{const t=$('t');t.style.height='';t.style.height=t.scrollHeight+'px'};
$('t').onkeydown=e=>{if(e.key=='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!ctl)send()}};
if(innerWidth<700)document.body.classList.add('shut');
(async()=>{
  const old={};if(localStorage.mk)old.munito=localStorage.mk.split('\n').filter(Boolean);if(localStorage.ok)old.openai=[localStorage.ok];
  await keys({set:old});localStorage.removeItem('mk');localStorage.removeItem('ok');draw();models()
})();
</script>"""

class H(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else body.encode())

    def local(self):
        return self.headers.get("Host", "").split(":")[0] in ("localhost", "127.0.0.1")

    def do_GET(self):
        if self.path == "/" and self.local():
            self.reply(200, PAGE, "text/html")
        else:
            self.reply(404, "Not found")

    def upstream(self, provider, path, keys, data=None):
        """Try each key; move on when one is refused or out of quota."""
        start = current.get(provider, 0)
        for step in range(len(keys)):
            i = (start + step) % len(keys)
            req = urllib.request.Request(BASE[provider] + path, data=data, headers={
                "Authorization": "Bearer " + keys[i], "Content-Type": "application/json",
                "User-Agent": "ai-chat/2.0"})
            try:
                r = urllib.request.urlopen(req, timeout=300)
                current[provider] = i
                return r, i
            except urllib.error.HTTPError as e:
                text = e.read()
                bad_key = e.code in (401, 402, 403, 429) or (e.code == 400 and b"API key" in text)
                if not bad_key or step == len(keys) - 1:
                    raise urllib.error.HTTPError(req.full_url, e.code, e.reason, e.headers, io.BytesIO(text))

    def do_POST(self):
        if not self.local() or self.headers.get("Content-Type") != "application/json":
            return self.reply(403, "Forbidden")
        try:
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/keys":
                data = saved_keys()
                if q.get("set"):
                    data.update(q["set"])
                    fd = os.open(KEYFILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    with os.fdopen(fd, "w") as f:
                        json.dump(data, f)
                    current.clear()
                return self.reply(200, json.dumps({p: ["..." + k[-4:] for k in data.get(p, [])] for p in BASE}), "application/json")
            provider = q["provider"]
            keys = saved_keys().get(provider)
            if not keys:
                return self.reply(400, "No key saved for this provider")
            if self.path == "/api/models":
                if provider == "openai":
                    ids = GROUPS["small"][1] + GROUPS["big"][1]
                    return self.reply(200, json.dumps({"data": [{"id": m} for m in ids]}))
                r, _ = self.upstream(provider, "/models", keys)
                return self.reply(200, r.read(), "application/json")
            self.chat(q, provider, keys)
        except urllib.error.HTTPError as e:
            self.reply(e.code, e.read())
        except Exception as e:
            self.reply(502, str(e))

    def chat(self, q, provider, keys):
        body = {"model": q["model"], "messages": q["messages"], "stream": True,
                "stream_options": {"include_usage": True}}
        if q["effort"]:
            body["reasoning_effort"] = q["effort"]
        hold = group = None
        if provider == "openai":
            group = next((g for g, (_, m) in GROUPS.items() if q["model"] in m), None)
            if not group:
                return self.reply(400, "Model is not in a free group, so it is blocked")
            body["max_completion_tokens"] = max(500, q["max"])
            cap = min(q["cap"][group], GROUPS[group][0])
            hold = reserve(group, cap, body)
            if not hold:
                return self.reply(429, f"Stopped: not enough left under your {cap:,} daily cap. "
                                       "Try a new chat, or wait for 00:00 UTC.")
        else:
            body["max_tokens"] = q["max"]
        try:
            r, i = self.upstream(provider, "/chat/completions", keys, json.dumps(body).encode())
        except urllib.error.URLError:  # refused or unreachable: nothing was generated
            if hold:
                add(group, -hold[0], hold[1])
            raise
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if hold:
            d = load()
            self.send_header("X-Note", f"Counted before this reply: {d[group] - hold[0]:,} ({group} models)")
        elif len(keys) > 1:
            self.send_header("X-Note", f"Using key {i + 1} of {len(keys)}")
        self.end_headers()
        used = None
        try:
            for line in r:
                if line.startswith(b"data:") and b'"usage"' in line:
                    usage = json.loads(line[5:]).get("usage")
                    if usage:
                        used = usage["total_tokens"]
                self.wfile.write(line)
                self.wfile.flush()
        except (OSError, ValueError):
            pass  # stopped or cut: the full hold stays counted
        finally:
            r.close()
            if hold and used is not None:
                add(group, used - hold[0], hold[1])

    def log_message(self, *a):
        pass

if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"Open http://localhost:{PORT}  (Ctrl+C to stop)")
    webbrowser.open(f"http://localhost:{PORT}")
    server.serve_forever()
