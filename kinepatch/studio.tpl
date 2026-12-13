<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>KinePatch Studio</title><style>
*{box-sizing:border-box}body{margin:0;color:#e5ebf6;background:#0e1116;font:14px system-ui,sans-serif;color-scheme:dark}
header,nav,.row{display:flex;align-items:center;justify-content:space-between;gap:12px}header{padding:16px 24px;border-bottom:1px solid #26303c}
strong{font-size:22px;letter-spacing:-.7px}strong span,a{color:#82eac6}small,label{color:#a5b4ca;font-size:13px;line-height:1.65}header small{margin-left:14px;font-family:monospace;letter-spacing:2px}
main{display:grid;grid-template-columns:295px 1fr;min-height:calc(100vh - 65px)}
aside{background:#161b23;border-right:1px solid #293443;padding:22px}
input,select,textarea,button{font:inherit;padding:10px;border:1px solid #323e50;border-radius:8px;background:#10161e;color:inherit;width:100%;max-width:100%}
label{display:block;margin-bottom:13px}select,input,textarea{margin-top:5px;color:#e4eefa}textarea{resize:vertical;min-height:110px}
button,select{cursor:pointer}button:hover{border-color:#8ae4c8}button:disabled{opacity:.6;cursor:wait}#go{background:#91edce;color:#122b22;font-weight:bold;margin:12px 0 20px}
#history button{text-align:left;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-bottom:6px}#history button.on{background:#203933;color:#94efcd}
h3{font-size:14px;margin:0 0 12px}section{min-width:0}nav{padding:12px 2.5%;border-bottom:1px solid #273141;flex-wrap:wrap}a{text-decoration:none;font-size:13px}
iframe{display:block;width:100%;height:calc(100vh - 124px);min-height:650px;border:0}#empty{margin:12vh auto;max-width:580px;width:85%;text-align:center}
#empty svg{width:100%;height:auto}h2{font-weight:520;font-size:23px}#empty img{width:100%}#status{color:#92e5ca}#alert{color:#fbb185}
[hidden]{display:none!important}@media(max-width:860px){main{grid-template-columns:1fr}aside{border-bottom:1px solid #354256}iframe{height:740px}}
</style><header><div><strong>Kine<span>Patch</span></strong><small>STUDIO</small></div><span id="status">Connecting</span></header>
<main><aside><form id="form"><h3>New motion</h3>
<label>Controller<select id="case"></select></label>
<label>Prompt<textarea id="prompt" placeholder="Bow twice, then stand upright."></textarea></label>
<div class="row"><label>Seconds<input id="seconds" type="number" min="1" max="20" step="0.1" value="4"></label><label>Samples<input type="number" id="samples" min="1" max="32" value="4"></label></div>
<label>Seed<input type="number" min="0" max="2147483647" id="seed" value="107"></label>
<small id="notice"></small><div id="alert"></div><button id="go">Generate</button></form>
<h3>History</h3><div id="history"></div></aside>
<section><nav id="links"><small>Playback</small></nav><div id="empty">
<svg viewBox="0 0 510 170" fill="none" stroke-width="8" stroke-linecap="round" stroke-linejoin="round">
<path stroke="#344456" stroke-width="1" d="M0 150H510M0 110H510M0 70H510M0 30H510"/>
<g stroke="#759ccc"><path d="M52 148L72 105L75 70L64 41M75 70L42 80M75 70L100 42M72 105L100 147"/><circle cx="61" cy="23" r="10"/></g>
<g stroke="#8ebfff"><path d="M157 147L190 134L163 107L201 79M196 82L168 55M196 82L228 114M164 107L147 138L198 147"/><circle cx="219" cy="69" r="10"/></g>
<g stroke="#86ddc3"><path d="M260 53L301 87L339 57M301 87L332 114L376 107M332 114L311 142M332 114L356 141"/><circle cx="392" cy="105" r="10"/></g>
<g stroke="#87f4ce"><path d="M416 148L438 107L439 70L446 40M439 70L407 90M439 70L470 75M438 107L469 148"/><circle cx="449" cy="23" r="10"/></g></svg>
<h2 id="title">Compare motion samples</h2><small>Choose a controller or describe a new motion. Compare the prediction, patch, and final result.</small><img id="progress" hidden></div>
<iframe id="screen" title="Synchronized comparison" hidden></iframe></section></main>
<script>
const $=s=>document.getElementById(s),names={kip:'Kip-up',roll:'Shoulder roll and turn',nod:'Three nods',limp:'Five limping steps, then sit',smith:'Four hammer strokes',sprint:'Full sprint',combo:'Three-part combo'}
let current='',state,last=''
function update(){const c=state.cases[$('case').value];$('prompt').value=c?.prompt||'';$('prompt').readOnly=!!c;$('seconds').disabled=!!c;$('seconds').value=c?c.frames/30:4;$('seed').value=c?.seed||107;$('notice').textContent=c?'Built-in controller. No vision service needed.':'Your prompt, skeleton previews, and measurements will go to '+state.agent+' for review.'}
function link(label,url){let a=document.createElement('a');a.textContent=label;a.href=url;a.target='_blank';a.rel='noopener';$('links').append(a);return a}
function syncDownload(){
 const a=$('download'),frame=$('screen')
 if(!a||frame.contentDocument?.location.pathname!==frame.getAttribute('src'))return
 const value=frame.contentDocument.getElementById('sample')?.value
 if(!/^\d+$/.test(value))return
 const id=value.padStart(2,'0')
 a.href=a.dataset.prefix+id+'.bvh'
 a.textContent='Download BVH · #'+id
}
$('screen').addEventListener('load',()=>{
 const doc=$('screen').contentDocument
 doc.addEventListener('click',syncDownload)
 doc.addEventListener('change',syncDownload)
 syncDownload()
})
function show(r){
 current=r.id
 for(let b of $('history').children)b.classList.toggle('on',b.dataset.id===current)
 $('screen').hidden=!r.ready;$('empty').hidden=r.ready;$('links').replaceChildren()
 const prefix='/'+r.id+'/'
 link('Run log',prefix+'run.json')
 if(r.ready){
 const src=prefix+(r.character?'character.html':'index.html')
 if($('screen').getAttribute('src')!==src)$('screen').src=src
 link('Open viewer',src);link('Skeleton view',prefix+'index.html');link('Prediction',prefix+'inspect.png')
 if(r.status==='rejected'||r.status==='needs_review'){
  const note=document.createElement('small')
  note.textContent=r.rounds?'Review required · Candidate only':'No accepted edit · Original motion'
  note.style.color='#fbb185';$('links').prepend(note)
 }
 if(r.bvh){
  const base=prefix+(r.rounds?'refine':'base')+'_'
  const a=link('Download BVH',base+String(r.pick).padStart(2,'0')+'.bvh')
  a.id='download';a.dataset.prefix=base;a.download='';a.removeAttribute('target')
  syncDownload()
 }
 }else{
 $('title').textContent=state.job.state==='failed'?'Check the local run log':'Generating · Rounds logged '+r.rounds+''
 $('progress').hidden=!r.inspect;if(r.inspect)$('progress').src=prefix+'inspect.png'
 }
}
async function poll(){
 state=await (await fetch('/state')).json()
 if(!$('case').options.length){for(let k of ['kip','roll','limp','sprint','smith','nod','combo'])$('case').add(new Option(names[k],k));$('case').add(new Option('Custom motion · Vision model',''));update()}
 const busy=state.job.state==='running'
 $('status').textContent=busy?'Generating…':state.job.state==='failed'?'Failed · Check the local log':'Ready'
 $('go').disabled=busy
 const token=JSON.stringify([state.runs,state.job])
 if(last===token)return;last=token
 $('history').replaceChildren()
 for(const r of state.runs){let b=document.createElement('button');b.dataset.id=r.id;b.textContent=(names[r.title]||r.title)+' · '+r.id.slice(-5);b.onclick=()=>show(r);$('history').append(b)}
 const r=state.runs.find(r=>r.id===current)||state.runs[0];if(r)show(r)
}
$('case').onchange=update
$('form').onsubmit=async e=>{
 e.preventDefault();$('go').disabled=true;$('alert').textContent=''
 const data=Object.fromEntries(['case','prompt','seconds','samples','seed'].map(k=>[k,$(k).value]))
 const r=await fetch('/run',{method:'POST',headers:{'X-Session':'__NONCE__','Content-Type':'application/json'},body:JSON.stringify(data)})
 if(!r.ok){$('alert').textContent='Check your settings or wait for the current job.';$('go').disabled=false;return}
 current=(await r.json()).id;await poll()
}
poll();setInterval(()=>poll().catch(()=>$('status').textContent='Disconnected'),2000)
</script></html>
