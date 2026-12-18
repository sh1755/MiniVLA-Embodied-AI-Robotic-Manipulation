const $=id=>document.getElementById(id);
const stages=[
['Convolutional neural network','Where are the cubes?','Three convolution blocks look for patterns in the image. Two extra channels give each pixel a horizontal and vertical coordinate. These let the network distinguish a blue patch on the left from one on the right.','RGB + XY → 5 channels → 128 features'],
['Gated recurrent unit','Which cube did you name?','The tokenizer keeps the first eight words. A GRU reads the word embeddings in order and summarises the instruction. Its memory covers words within the sentence. Each new camera frame is processed separately.','“Lift the blue cube” → 4 tokens → 64 features'],
['Multilayer perceptron','Where is the gripper now?','The model receives the end effector’s X, Y and Z coordinates in metres and a normalised finger opening. A small neural network turns these four measurements into a representation of the current robot state.','[x, y, z, width] → 32 features'],
['Feature-wise linear modulation','How do words change the image features?','After convolution blocks two and three, the language vector scales and shifts each visual channel. A response of 0.8, scaled by 1.25 and shifted by −0.1, becomes 0.9. The model joins the visual, language and state features.','F′ = (1 + γ) × F + β   ·   224 combined features'],
['Action head','How far should it move?','Two hidden layers predict three displacement scores and a gripper score. In simulation, a normalised X value of 0.2 corresponds to 3 mm. A sigmoid converts the last score into a closing probability.','Δx = 0.2 × 15 mm = 3 mm']
];
const buttons=[...document.querySelectorAll('[data-stage]')];
function select(i){buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));['kind','question','answer','math'].forEach((key,j)=>$(key).textContent=stages[i][j])}
buttons.forEach((b,i)=>b.onclick=()=>select(i));select(0);
const vid=document.querySelector('video');
function play(sec){vid.currentTime=sec;vid.play().catch(()=>{})}
$('watch').onclick=()=>play(0);
document.querySelectorAll('[data-sec]').forEach(b=>b.onclick=()=>play(+b.dataset.sec));
const data=[[24,.012531,1.113421,67.6],[25,.012938,1.139843,67],[26,.012786,1.145492,67],[27,.011626,1.164991,67],[28,.012012,1.175687,67.3],[29,.011427,1.1775,67.6],[30,.011311,1.179328,67.6]];
const g=$('graph');
function draw(name,attrs,t=''){let el=document.createElementNS('http://www.w3.org/2000/svg',name);Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));el.textContent=t;g.append(el)}
function label(x,y,t){draw('text',{x,y,'text-anchor':'middle',fill:'#4b6362','font-size':16},t)}
const Y=v=>145-(v-1.1)*1200;
[1.1,1.15,1.2].forEach(v=>{label(23,Y(v)+5,v.toFixed(2));draw('line',{x1:55,x2:443,y1:Y(v),y2:Y(v),stroke:'#dbe5e2'})});
draw('polyline',{points:data.map((d,i)=>(64+i*61)+','+Y(d[2])).join(' '),stroke:'#b84926','stroke-width':3,fill:'none'});
data.forEach(([ep,tr,val,a],i)=>{let x=64+i*61;label(x,172,ep);draw('circle',{cx:x,cy:Y(val),r:5,fill:'#b84926'});const row=$('rows').insertRow();[ep,tr.toFixed(6),val.toFixed(6),a.toFixed(1)+'%'].forEach(t=>row.insertCell().textContent=t)});
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('commands').textContent);$('copy').textContent='Copied'}catch{const r=document.createRange();r.selectNodeContents($('commands'));const s=window.getSelection();s.removeAllRanges();s.addRange(r);$('copy').textContent='Press Ctrl/Cmd + C'}setTimeout(()=>$('copy').textContent='Copy commands',2500)};
