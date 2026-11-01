# -*- coding: utf-8 -*-
"""Build a local, read-only recognition reviewer from the exact recorded states."""
from pathlib import Path
import json,os,html
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027')
OUT=ROOT/'识别核实';OUT.mkdir(exist_ok=True)
KEEP=('f','t','match_elapsed','whiteout','red_len','red_px','red_cells','red_head','head_px_f','red_eye','head_age',
      'orient','red_identity_evidence','head_guard_ok','policy_heading','opponent_heads','snake_cells','own_path',
      'policy_body_path','policy_body_source','policy_path_trust','planned_route','planning_hard_cells','dia_cells',
      'ball_cells','gem_best','why','dir','execution','attack')
samples=[]
for number in (267,268):
    folder=next(ROOT.glob(f'round_{number}_*'))
    rows={}
    for path in sorted((folder/'logs').glob('live*.jsonl')):
        for line in path.read_text(encoding='utf8').splitlines():
            row=json.loads(line);rows[row['f']]=row
    native={}
    for line in (folder/'opponents.jsonl').read_text(encoding='utf8').splitlines():
        row=json.loads(line);native[row['video_frame']]=row
    for raw in sorted((folder/'frames_dump').glob('pf[0-9][0-9][0-9][0-9][0-9].png')):
        index=int(raw.stem[2:]);frame=index+1;row=rows.get(frame)
        if row is None:continue
        mask=raw.with_name(raw.stem+'_mask.png')
        state={k:row.get(k)for k in KEEP}
        sample=dict(id=f'{number}:{frame}',round=number,pf=index,
            original=os.path.relpath(raw,OUT).replace(os.sep,'/'),
            mask=os.path.relpath(mask,OUT).replace(os.sep,'/')if mask.exists()else None,
            log=str(next((folder/'logs').glob('live*.jsonl'))),state=state,
            perception_before_temporal=native.get(frame,{}).get('snakes',{}))
        if number==267 and frame==472:
            sample['note']='复核：f=472确有红头高光误读，但没有破坏本段围堵；f=475实际碰到紫身并转出，随后紫蛇消失并复活。此帧清方向约一轮，不能据此认定堵蛇失败。'
        elif number==267 and frame==475:
            sample['note']='成功封口样本：红蛇头(16,6)接触前方(16,7)紫蛇身体后向左转出；按当帧身体占格，紫头只能在4格小区域内移动。'
        elif number==267 and 463<=frame<=478:
            sample['note']='连续转弯与补口阶段：核对红蛇头、紫蛇头、实际身体是否与叠加一致。'
        else:sample['note']='尚未人工标注；此处展示的是当时算法输出，不是正确答案。'
        samples.append(sample)
(OUT/'逐帧识别数据.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf8')

template=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>蛇对蛇：识别逐帧核实</title><style>
*{box-sizing:border-box}body{margin:0;background:#10151e;color:#e5eaf0;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}header{padding:18px 24px;background:#192332;position:sticky;top:0;z-index:2}h1{font-size:22px;margin:0 0 6px}p{margin:6px 0}.small{color:#aebed0;font-size:13px}.layout{display:grid;grid-template-columns:minmax(600px,1.7fr) minmax(320px,1fr);gap:18px;padding:18px}.card{background:#192332;border:1px solid #314156;border-radius:10px;padding:14px}button,select,input,textarea{font:inherit;color:inherit;background:#23334a;border:1px solid #526780;border-radius:5px;padding:6px 10px}button{cursor:pointer}button:hover{background:#365372}.tools{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:9px 0}label{cursor:pointer;white-space:nowrap}input[type=checkbox]{accent-color:#50c4ff}canvas{display:block;width:100%;height:auto;background:#0e1823}#slider{width:100%}#note{color:#ffdc83}.pill{display:inline-block;padding:2px 6px;border:1px solid #526780;border-radius:4px;margin-right:7px}table{width:100%;table-layout:fixed;border-collapse:collapse;font-size:13px}td{overflow-wrap:anywhere}td:first-child,th:first-child{width:34%}td,th{border-bottom:1px solid #33445a;padding:6px;text-align:left;vertical-align:top}pre{white-space:pre-wrap;word-break:break-all;font-size:12px;max-height:400px;overflow:auto}textarea{width:100%;min-height:65px}.alert{border-left:3px solid #ffdc83;padding-left:10px}.muted{color:#9fb0c2}@media(max-width:1000px){.layout{display:block}.card{margin-bottom:14px}}a{color:#77cfff}
</style><header><h1>识别逐帧核实 · 实机已暂停</h1><p>原图、颜色 mask、最终识别和策略推测分层展示。所有叠加都来自当时日志，不能当作人工正确答案。</p><div class="small">棋盘 29×25 格；左上角为(0,0)，向右 x 增大，向下 y 增大；原图 928×800 像素，每格32像素。</div></header>
<div class="layout"><section><div class="card"><div class="tools"><button id="prev">上一帧 ←</button><button id="next">下一帧 →</button><select id="round"><option value="all">267、268局</option><option value="267">第267局</option><option value="268">第268局</option></select><button id="error">跳到高光误识别样本</button></div><input id="slider" type="range" min="0" value="0"><div id="caption"></div><div class="tools"><label><input type="radio" name="base" value="original" checked>原图＋识别叠加</label><label><input type="radio" name="base" value="mask">旧颜色mask（中间结果）</label></div><div class="tools" id="layers"><label><input id="grid" type="checkbox" checked>格子坐标</label><label><input id="cells" type="checkbox" checked>时序后身体占格</label><label><input id="heads" type="checkbox" checked>头部输出与方向</label><label><input id="native" type="checkbox">感知输出占格（时序层前）</label><label><input id="history" type="checkbox">策略身体（含历史）</label><label><input id="items" type="checkbox">钻石／刺球位置</label><label><input id="route" type="checkbox">计划路线</label></div><canvas id="board" width="1000" height="872"></canvas><p id="hover" class="small">移动鼠标查看像素／格子坐标；点击锁定。</p><p id="note" class="alert"></p></div><div class="card"><b>你核实后的标注</b><p class="small">标注只保存在此浏览器，不会发送任何内容；可导出JSON交给后续离线修正使用。</p><div class="tools"><select id="label"><option value="unreviewed">未核实</option><option value="correct">本帧主要识别正确</option><option value="red_head">红蛇头／眼睛状态错误</option><option value="enemy_head">敌蛇头／方向错误</option><option value="body">身体占格或颜色归属错误</option><option value="items">道具／刺球错误</option><option value="uncertain">画面遮挡，无法判断</option></select><button id="save">保存本帧标注</button><button id="export">导出我的核实记录</button></div><textarea id="comment" placeholder="例如：红蛇实际头在(16,4)，钻石高光不是蛇眼；蓝蛇漏了(20,4)。"></textarea><p id="saved" class="small"></p></div></section>
<aside><div class="card"><b>本帧结构化输出</b><div id="details"></div><p class="small">R=红蛇头；B／P=蓝／紫蛇的策略头部估计，箭头是估计方向。H0表示红蛇头部观测年龄为0帧，并不保证正确。</p></div><div class="card"><b>层和来源说明</b><table><tr><th>层</th><th>具体含义</th></tr><tr><td>旧颜色mask</td><td>独立诊断线程只运行缩小、颜色分类、形态学清理。红类→绿，橙类→品红，紫类→黄，蓝类→蓝。不是最终选中的蛇身，也没有头部定位。</td></tr><tr><td>感知输出占格</td><td>同帧Perception.run输出，来自opponents.jsonl；已含感知内部的主体选择及闪光补全，尚未经过track/sense。</td></tr><tr><td>时序后身体占格</td><td>主日志snake_cells：经过track、sense等处理的各蛇占格，实线。含时序处理，不能理解成逐像素原始观测。</td></tr><tr><td>红蛇头</td><td>主日志head_px_f、red_head、red_eye、head_age、orient；圈出时序处理后的像素位置；Belief可能再修正，不能据此直接等同规划头位。</td></tr><tr><td>敌蛇头</td><td>opponent_heads：策略专用追踪结果；可能由端点运动、格子运动或短暂沿用得到，不是额外人工标注。</td></tr><tr><td>策略身体／路线</td><td>policy_body_path可能含历史补全；planned_route是准备走的路线，都不是已发生的真实运动。</td></tr></table></div><details class="card"><summary>本帧完整识别字段JSON</summary><pre id="json"></pre></details></aside></div>
<script>const DATA=__DATA__;let list=DATA,idx=0,locked=false;const $=id=>document.getElementById(id),ctx=$('board').getContext('2d'),colors={red:'#ff6659',org:'#ffb347',pur:'#d287ff',blu:'#48b6ff'};let pictures={},marks={};try{marks=JSON.parse(localStorage.getItem('snake-recognition-review')||'{}')}catch{}const value=v=>v==null?'未记录':typeof v==='object'?JSON.stringify(v):String(v);function current(){return list[idx]}function point(c){return [(c[0]+.5)*32,(c[1]+.5)*32]}function strokePath(path,color,dash=[]){if(!path||!path.length)return;ctx.strokeStyle=color;ctx.lineWidth=3;ctx.setLineDash(dash);ctx.beginPath();path.forEach((c,i)=>{let p=point(c);i?ctx.lineTo(...p):ctx.moveTo(...p)});ctx.stroke();ctx.setLineDash([])}function cellLayer(groups,dash,fill){for(let[k,a]of Object.entries(groups||{})){let cells=Array.isArray(a)?a:a.cells;if(!cells)continue;ctx.strokeStyle=colors[k]||'#fff';ctx.fillStyle=(colors[k]||'#fff')+'20';ctx.lineWidth=1.8;ctx.setLineDash(dash);for(let[x,y]of cells){if(fill)ctx.fillRect(x*32+2,y*32+2,28,28);ctx.strokeRect(x*32+2,y*32+2,28,28)}}ctx.setLineDash([])}function head(p,text,color,direction){if(!p)return;ctx.fillStyle='#081018';ctx.strokeStyle=color;ctx.lineWidth=3;ctx.beginPath();ctx.arc(...p,12,0,Math.PI*2);ctx.fill();ctx.stroke();ctx.fillStyle='#fff';ctx.font='bold 16px sans-serif';ctx.fillText(text,p[0]+15,p[1]-10);if(direction){let e=[p[0]+direction[0]*42,p[1]+direction[1]*42];ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...e);ctx.stroke();let a=Math.atan2(direction[1],direction[0]);ctx.beginPath();ctx.moveTo(...e);ctx.lineTo(e[0]-10*Math.cos(a-.5),e[1]-10*Math.sin(a-.5));ctx.moveTo(...e);ctx.lineTo(e[0]-10*Math.cos(a+.5),e[1]-10*Math.sin(a+.5));ctx.stroke()}}async function draw(){const sample=current(),s=sample.state,base=document.querySelector('[name=base]:checked').value;let src=sample[base]||sample.original;if(!pictures[src]){let im=new Image();im.src=src;await im.decode();pictures[src]=im}if(current().id!==sample.id)return;ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,1000,872);ctx.fillStyle='#10151e';ctx.fillRect(0,0,1000,872);ctx.save();ctx.translate(48,32);ctx.imageSmoothingEnabled=false;ctx.drawImage(pictures[src],0,0,928,800);if(base==='original'){if($('history').checked)strokePath(s.policy_body_path,'#fff',[7,5]);if($('native').checked)cellLayer(sample.perception_before_temporal,[4,4],false);if($('cells').checked)cellLayer(s.snake_cells,[],true);if($('route').checked)strokePath(s.planned_route,'#ffea65',[10,4]);if($('items').checked){for(let c of s.dia_cells||[])head(point(c),'D','#85fff6');for(let c of s.ball_cells||[])head(point(c),'X','#ff4f5b')}if($('heads').checked){head(s.head_px_f,'R H'+value(s.head_age),colors.red,s.policy_heading);for(let[k,h]of Object.entries(s.opponent_heads||{})){if(!['blu','pur'].includes(k))continue;head(h.pixel||point(h.cell),k==='blu'?'B':'P',colors[k],h.direction)}}}if($('grid').checked){ctx.lineWidth=.65;ctx.strokeStyle='#ffffff45';for(let x=0;x<=29;x++){ctx.beginPath();ctx.moveTo(x*32,0);ctx.lineTo(x*32,800);ctx.stroke()}for(let y=0;y<=25;y++){ctx.beginPath();ctx.moveTo(0,y*32);ctx.lineTo(928,y*32);ctx.stroke()}ctx.fillStyle='#c6d9ec';ctx.font='12px sans-serif';for(let x=0;x<29;x++)ctx.fillText(x,x*32+10,-10);for(let y=0;y<25;y++)ctx.fillText(y,-27,y*32+20)}ctx.restore()}
function render(){let sample=current(),s=sample.state;$('slider').max=list.length-1;$('slider').value=idx;$('caption').textContent=`第${sample.round}局 · 原图 ${'pf'+String(sample.pf).padStart(5,'0')+'.png'} · 对应日志f=${s.f} · 对局${value(s.match_elapsed)}秒 · ${idx+1}/${list.length}`;$('note').textContent=sample.note;let rows=[['红蛇头像素',s.head_px_f],['红蛇头格子',s.red_head],['红蛇长度／占格数',[s.red_len,s.red_cells]],['红色掩膜像素（半分辨率）',s.red_px],['眼睛状态',s.red_eye],['头部年龄／定位方式',[s.head_age,s.orient]],['红蛇身份依据',s.red_identity_evidence],['头部运动校验',s.head_guard_ok],['策略采用朝向',s.policy_heading],['泛白',s.whiteout],['策略身体来源',[s.policy_body_source,s.policy_path_trust]]];for(let[k,h]of Object.entries(s.opponent_heads||{})){if(!['blu','pur'].includes(k))continue;rows.push([`${k==='blu'?'蓝':'紫'}蛇头`,{cell:h.cell,pixel:h.pixel,direction:h.direction,speed:h.speed,witness:h.endpoint_witness||h.gradient_witness||'格子追踪',held:h.endpoint_held||h.continuity_held||false}])}$('details').innerHTML='<table>'+rows.map(([k,v])=>`<tr><td>${k}</td><td>${String(value(v)).replaceAll('&','&amp;').replaceAll('<','&lt;')}</td></tr>`).join('')+'</table>';$('json').textContent=JSON.stringify({source_log:sample.log,frame:s.f,state:s,perception_before_temporal:sample.perception_before_temporal},null,2);let mark=marks[sample.id]||{};$('label').value=mark.label||'unreviewed';$('comment').value=mark.comment||'';$('saved').textContent=mark.updated?'本帧标注已保存：'+mark.updated:'';locked=false;draw()}
function move(d){idx=Math.min(list.length-1,Math.max(0,idx+d));render()}$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);$('slider').oninput=e=>{idx=+e.target.value;render()};$('round').onchange=e=>{list=DATA.filter(x=>e.target.value==='all'||String(x.round)===e.target.value);idx=0;render()};$('error').onclick=()=>{$('round').value='all';list=DATA;idx=DATA.findIndex(x=>x.id==='267:472');render()};document.querySelectorAll('#layers input,[name=base]').forEach(e=>e.onchange=draw);document.addEventListener('keydown',e=>{if(['TEXTAREA','INPUT','SELECT'].includes(e.target.tagName))return;if(e.key==='ArrowRight')move(1);if(e.key==='ArrowLeft')move(-1)});function hover(e){if(locked&&e.type!=='click')return;let b=$('board').getBoundingClientRect(),x=(e.clientX-b.left)*1000/b.width-48,y=(e.clientY-b.top)*872/b.height-32;if(x<0||y<0||x>=928||y>=800)return;let c=[Math.floor(x/32),Math.floor(y/32)],s=current().state,owners=Object.entries(s.snake_cells||{}).filter(([k,a])=>a.some(q=>q[0]===c[0]&&q[1]===c[1])).map(x=>x[0]);$('hover').textContent=`像素(${x.toFixed(1)},${y.toFixed(1)}) · 格子(${c}) · 最终占格：${owners.join('、')||'未识别为蛇身'}${e.type==='click'?' · 已锁定，再点可解除':''}`;if(e.type==='click')locked=!locked}$('board').onmousemove=hover;$('board').onclick=hover;$('save').onclick=()=>{marks[current().id]={round:current().round,log_frame:current().state.f,pf:current().pf,label:$('label').value,comment:$('comment').value,updated:new Date().toISOString()};localStorage.setItem('snake-recognition-review',JSON.stringify(marks));$('saved').textContent='已保存在本机浏览器；请导出JSON以便后续逐条修正。'};$('export').onclick=()=>{let blob=new Blob([JSON.stringify({schema:1,coordinate_system:'928x800 pixels; 29x25 grid; zero-based',annotations:marks},null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='识别核实_人工标注.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};idx=DATA.findIndex(x=>x.id==='267:472');render();</script></html>'''
(OUT/'识别逐帧核实.html').write_text(template.replace('__DATA__',json.dumps(samples,ensure_ascii=False).replace('</','<\\/')),encoding='utf8')

# Compact visual with the exact old mask and the actual adopted head location.
sample=next(x for x in samples if x['id']=='267:472')
raw=Image.open(OUT/sample['original']).convert('RGB');mask=Image.open(OUT/sample['mask']).convert('RGB')
font=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',22);small=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',17)
canvas=Image.new('RGB',(1440,770),'#10151e');d=ImageDraw.Draw(canvas)
d.text((22,16),'第267局：pf00471.png 对应主日志 f=472（第24秒附近）',font=font,fill='white')
d.text((22,56),'左：原始画面＋当时采用的红蛇头位置；右：旧颜色mask，仅为中间结果',font=small,fill='#bdcada')
left=raw.resize((696,600));right=mask.resize((696,600),Image.Resampling.NEAREST)
canvas.paste(left,(20,100));canvas.paste(right,(724,100));d=ImageDraw.Draw(canvas)
x,y=sample['state']['head_px_f'];x=20+x*.75;y=100+y*.75
d.ellipse((x-14,y-14,x+14,y+14),outline='#ff4d4d',width=4)
d.line((x,y,x+80,y-45),fill='#ff4d4d',width=3)
d.text((x+22,y-82),'算法采用的头部',font=small,fill='#ff8989')
d.text((20,715),'本帧日志：head=(600.95,168.22)，格子=(18,5)，eye=buffer，head_age=0，orient=eyes。',font=small,fill='white')
d.text((20,744),'mask配色：红类→绿；橙类→品红；紫类→黄；蓝类→蓝。mask本身不标头尾／方向／路径。',font=small,fill='#bdcada')
canvas.save(OUT/'mask与最终头部输出对照.png')
readme='''# 识别核实说明

实机已经暂停；不会自动开新局。9次死亡目标暂不验收，接下来先提高识别准确率。

当前没有人工真值标注集，无法给出可信的识别准确率百分比。用户核实大多数采样帧未见明显误识别；已知f=472局部高光误读未破坏本段实际围堵。不能据此断定整体识别不可靠或将未达到9次归因于识别。

## 如何核实

打开“识别逐帧核实.html”，默认定位到第267局主日志f=472的高光误识别样本。可以逐帧前后切换、选择第267/268局、显示格子坐标、点击格子查看代码占格。默认叠加“时序后身体占格”和“头部输出”，可单独打开感知输出、策略历史身体、计划路线。

记录标注只在本机浏览器localStorage保存；可导出JSON。人工标注需要具体区分红蛇头、敌头、身体和道具，不能把颜色mask的像素分类正确率当成整体识别准确率。

## 旧mask的准确含义

旧_mask.png由独立DiagnosticWriter线程生成。它调用per.work缩小到464×400，再调用families和clean，只把各颜色类别的掩膜涂在缩小原图上：红类RGB(0,255,0)绿色，橙类RGB(255,0,255)品红，紫类RGB(255,255,0)黄色，蓝类RGB(0,128,255)蓝色。后绘制的类别会覆盖前面的重叠像素。

诊断线程没有运行完整Perception.run、主体选择、眼睛配对、track、sense、attention或策略；也没有主识别器的同一份时序状态。因此它是颜色分类诊断图，不是控制所用信息的完整快照。mask中道具被涂色，不代表最终算法把该道具认成了蛇；后续还有形状、主体、尺寸和位置筛选。

## 原图与日志对齐

bot在本轮frames递增之前保存pfNNNNN，而主日志在递增后记录f，所以pf00471.png对应主日志f=472，不能直接按相同数字对齐。该对齐已用录像相邻帧的像素差交叉核对：原图最接近MP4零基索引471，即视频第472帧。

## 主要字段

|字段|含义|
|---|---|
|head_px_f|最终红蛇头部像素坐标，基于928×800原图|
|red_head|红蛇头所在格子，(x,y)，左上角(0,0)|
|red_eye|normal普通眼、item道具加速眼、buffer碰撞缓冲眼；这是算法判断，可能误判|
|head_age|头部观测年龄，0表示当帧新观测，>0表示沿用或补偿，不是置信概率|
|orient|eyes/motion/unknown：头部定位方式|
|red_identity_evidence|红蛇主体归属依据，例如eyes+prev|
|red_len/red_cells/red_px|估计长度、身体占格数、半分辨率感知掩膜像素数；不是结算分|
|snake_cells|track/sense之后各蛇的占格列表，仍可能含时序修复|
|opponents.jsonl.snakes|Perception.run输出、track/sense之前；已含感知内部主体选择和闪光补全，不是人工真值|
|opponent_heads|策略专用的蓝紫头部估计；cell/pixel/direction/speed/at以及endpoint_witness等证据|
|policy_heading|策略采用的朝向，可能比实际转弯晚一帧；不是蛇眼直接测量|
|policy_body_path|策略采用的红蛇身体路径，可能包含历史补全|
|planned_route|计划路线，不是已经走过的真实身体|
|dia_cells/ball_cells|日志中的钻石和刺球位置；gem_best还可能含记忆或推断|
|planning_hard_cells|规划使用的障碍集合，不能等同于当前原始像素分割|

方向(1,0)右、(-1,0)左、(0,1)下、(0,-1)上。可视化圈R是最终红头输出；B/P圈及箭头是蓝/紫蛇策略头估计。当前没有已校准的置信度分数。

## 已确认的问题

1. 第267局f=472把(600.95,168.22)附近钻石高光当作红蛇头和buffer；实际白眼位于左侧真实红头。请用原图核实具体真实坐标，不把本报告作为人工真值。
2. 蓝紫策略专用旧颜色范围漏掉紫头H126–128并与蓝类重叠；第264局起已改用端点运动追踪。这不等于整套身体和头部已达到高准确率。
3. 实际转弯与原计划有位置差异，但第267局f=475实际碰身且闭合小区域，随后紫蛇死亡。因此不能把偏离原计划或接触计数为0直接判为封口失败；后续以这段实际成功动作为回归对照。

后续先以人工标注过的录屏样本做离线对照，再改识别；不在核实前继续启动实机堵蛇试验。
'''
(OUT/'识别核实说明.md').write_text(readme,encoding='utf8')
print(json.dumps(dict(samples=len(samples),viewer=str(OUT/'识别逐帧核实.html'),preview=str(OUT/'mask与最终头部输出对照.png')),ensure_ascii=False))
