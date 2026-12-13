<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KinePatch · Motion review</title>
<style>
*{box-sizing:border-box}body{background:#0e1116;color:#eaf0fb;font:14px system-ui,sans-serif;font-variant-numeric:tabular-nums;margin:0;color-scheme:dark}
main{max-width:1560px;width:95%;margin:auto;padding:24px 0}header,nav,footer,.bar,.labels,.stats{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between}b{font-size:23px;letter-spacing:-.8px}b span{color:#72e3bf}
small,#prompt,footer{color:#a4b0c4;font-size:13px}#prompt{line-height:1.6;max-width:95ch}
button,select{font:inherit;color:inherit;background:#202732;border:1px solid #303946;border-radius:7px;height:34px;padding:0 12px;cursor:pointer}
button:hover,select:hover{border-color:#83b0f5}#play{background:#a4ecd5;color:#12342d;font-weight:bold;min-width:64px}
#view{position:relative;border:1px solid #343d4b;border-radius:14px 14px 0 0;overflow:hidden;margin-top:15px;background:radial-gradient(ellipse at 50% 60%,#303e50,#181e28 85%)}
canvas{width:100%;display:block;height:clamp(290px,58vh,920px);touch-action:none;cursor:grab}
.labels{position:absolute;inset:0 0 auto;pointer-events:none;gap:0}
.labels div,.stats div{width:50%;padding:14px 20px;color:#9ebfff;font-size:16px;font-weight:600}
.labels div+div,.stats div+div{color:#72e3bf}
#view:after{content:"";position:absolute;left:50%;top:0;bottom:0;width:1px;background:#455064}
.stats{background:#1b212c;border-radius:0 0 12px 12px;gap:0}.stats div{font-size:13px;text-align:center}
#seek{flex:1;accent-color:#87e5c8;min-width:80px}footer{margin-top:12px;justify-content:space-between}
details{margin-top:18px;color:#a8b8cc}pre{white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:750px){canvas{height:63vw;min-height:165px}.labels div,.stats div{font-size:12px;padding:9px}button,select{font-size:12px;padding:0 7px}main{padding:12px 0}}
</style><main>
<header><b>Kine<span>Patch</span></b><small id="meta"></small><nav><button id="prev">‹</button><select id="sample"></select><button id="next">›</button></nav></header>
<p id="prompt"></p>
<nav><select id="mode"><option value="01">Baseline vs. patched</option><option value="23">Step 65 · Before vs. after</option><option value="31">Draft vs. final</option><option value="20">Prediction vs. baseline</option></select>
<select id="angle"><option value="90">Side</option><option value="35">Three-quarter</option><option value="0">Front</option><option value="180">Back</option></select>
<button id="home">Reset view</button><button id="full">Full screen</button><small id="state"></small></nav>
<div id="view"><canvas id="cv"></canvas><div class="labels"><div></div><div></div></div></div>
<div class="stats"><div></div><div></div></div>
<footer><button id="play">Pause</button><button id="back">−1</button><button id="ahead">+1</button><span id="time"></span><input type="range" id="seek" min="0" value="0"><span id="frameno"></span><select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option><option>1.5</option><option>2</option></select></footer>
<footer><span>Drag to rotate · Scroll to zoom · Space to pause · ← → to step</span><span>Source skeleton · Blue left · Orange right</span></footer>
<details><summary>Patch and metrics</summary><pre id="log"></pre></details>
</main><script>
const db=__DATA__, $=id=>document.getElementById(id),cv=$('cv'),ctx=cv.getContext('2d'),n=db.frames
const paths=db.tracks.map(s=>new Float32Array(Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer))
const labels=['Baseline','Patched','Step 65 prediction','Patch draft']
if(db.record.selected_round===0){
 labels[1]='Original · No edit';labels[3]='Unedited prediction'
 $('mode').options[0].textContent='Original motion · No edit'
}else if(['rejected','needs_review'].includes(db.state)){
 labels[1]='Candidate · Review required'
}
let idx=db.pick,f=0,yaw=1.57,pitch=.15,zoom=1,playing=true,drag
$('meta').textContent='SOMA-RP   /   30 FPS   /   '+db.samples+(db.samples===1?' sample':' samples')
$('prompt').textContent=db.prompt;$('log').textContent=JSON.stringify(db.record,null,2)
$('state').textContent=db.state.replaceAll('_',' ')
for(let i=0;i<db.samples;i++)$('sample').add(new Option('Sample #'+String(i).padStart(2,'0'),i))
$('seek').max=n-1
function refresh(){
 $('sample').value=idx
 Array.from($('mode').value,Number).forEach((s,i)=>{
 document.querySelectorAll('.labels div')[i].textContent=labels[s]
 document.querySelectorAll('.stats div')[i].textContent=db.stats[s][idx]})
}
function draw(){
 const w=cv.clientWidth/2,h=cv.clientHeight,d=Math.min(2,devicePixelRatio)
 if(cv.width!==Math.round(2*w*d)||cv.height!==Math.round(h*d)){cv.width=Math.round(2*w*d);cv.height=Math.round(h*d)}
 ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w*2,h)
 const t=Math.floor(f),a=f-t,m=Math.min(t+1,n-1),scale=zoom*Math.min(w/2.65,h/2.45),c=Math.cos(yaw),s=Math.sin(yaw)
 Array.from($('mode').value,Number).forEach((k,i)=>{
 ctx.save();ctx.beginPath();ctx.rect(i*w,0,w,h);ctx.clip()
 const v=paths[k],at=(t,j)=>v[(idx*n+t)*84+j],mix=j=>at(t,j)*(1-a)+at(m,j)*a
 const ox=mix(0),oz=mix(2)
 function project(x,y,z){const deep=z*c-x*s;return [(i+.5)*w+scale*(x*c+z*s),h*.52+scale*((.88-y)*Math.cos(pitch)+deep*Math.sin(pitch)),deep]}
 const pts=Array.from({length:28},(_,j)=>project(mix(3*j)-ox,mix(3*j+1),mix(3*j+2)-oz))
 function line(p,q,color,r){ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.lineWidth=r;ctx.strokeStyle=color;ctx.stroke()}
 for(let u=-10;u<=10;u++){let x=u/2-ox%.5,z=u/2-oz%.5;line(project(x,0,-5),project(x,0,5),'#435164',.75);line(project(-5,0,z),project(5,0,z),'#435164',.75)}
 ctx.lineCap='round'
 const bones=[[0,3,.17],[3,4,.205],[4,6,.083],[3,11,.09,1],[3,16,.09,2],[11,12,.073,1],[12,13,.058,1],[13,14,.043,1],[16,17,.073,2],[17,18,.058,2],[18,19,.043,2],[0,20,.135,1],[0,24,.135,2],[20,21,.112,1],[21,22,.086,1],[22,23,.069,1],[24,25,.112,2],[25,26,.086,2],[26,27,.069,2],[6,6,.176],[6,8,.047]]
 const depth=b=>pts[b[0]][2]+pts[b[1]][2]
 for(const [j,l,r,col] of bones.sort((a,b)=>depth(a)-depth(b))){
 line(pts[j],pts[l],'#16212f',scale*r+2);line(pts[j],pts[l],col===1?'#92baff':col===2?'#ffa673':'#d4e5fb',scale*r)}
 ctx.restore()})
 $('seek').value=t;$('frameno').textContent=(t+1)+' / '+n;$('time').textContent=(f/30).toFixed(2)+' s'
}
function play(v){playing=v;$('play').textContent=v?'Pause':'Play'}
function seek(j){play(false);f=(n+j)%n;draw()}
function change(i){idx=(i+db.samples)%db.samples;f=0;refresh()}
$('sample').onchange=()=>change(+$('sample').value);$('prev').onclick=()=>change(idx-1);$('next').onclick=()=>change(idx+1)
$('mode').onchange=refresh;$('play').onclick=()=>play(!playing);$('seek').oninput=()=>seek(+$('seek').value)
$('back').onclick=()=>seek(Math.floor(f)-1);$('ahead').onclick=()=>seek(Math.floor(f)+1)
$('home').onclick=$('angle').onchange=()=>{yaw=+$('angle').value*Math.PI/180;pitch=.15;zoom=1}
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,yaw,pitch]}
cv.onpointermove=e=>{if(drag){yaw=drag[2]+.012*(e.clientX-drag[0]);pitch=Math.max(-1.4,Math.min(1.4,drag[3]+.01*(e.clientY-drag[1])))}}
cv.onlostpointercapture=()=>drag=null
cv.onwheel=e=>{e.preventDefault();zoom=Math.min(3,Math.max(.5,zoom*Math.exp(-e.deltaY*.001)))}
document.onkeydown=e=>{if(e.target.tagName==='SELECT')return;if(e.code==='Space'){e.preventDefault();play(!playing)}else if(['ArrowLeft','ArrowRight'].includes(e.code)){e.preventDefault();seek(Math.floor(f)+(e.code==='ArrowLeft'?-1:1))}}
let last=performance.now()
function tick(now){if(playing)f=(f+Math.max(0,Math.min(now-last,150))*.03*+$('speed').value)%n;last=now;draw();requestAnimationFrame(tick)}
refresh();requestAnimationFrame(tick)
</script></html>
