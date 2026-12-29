'use strict';
window.packs=Object.create(null);
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const data=JSON.parse($('#index').textContent), rows=data.rows;
const models=new Map(rows.map(d=>[d.model,d.title]));
const byID=new Map(rows.map(d=>[d.id,d]));
const base='https://github.com/'+data.repo;
const slots={preprocessing:'预处理',embedding_tokenization:'嵌入',encoder:'编码',decoder:'解码',postprocessing:'后处理'};
const tasks={forecast:'预测',imputation:'插补',anomaly_detection:'异常检测',classification:'分类'};
const kindNames={slot:'槽位实现',noop:'透传',testf:'TestF 调用',span:'功能对应',standalone:'独立查看'};
const batchNames={coarse:'十模型粗拆',af13:'历史拆解'};
const icons={
  moon:'<path d="M21 13.4A9.3 9.3 0 0 1 10.6 3 9.3 9.3 0 1 0 21 13.4Z"/>',
  sun:'<circle cx="12" cy="12" r="4"/><path d="M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1.5 1.5m13 13L20 20M4 20l1.5-1.5m13-13L20 4"/>',
  book:'<path d="M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14"/>',
  reset:'<path d="M3.5 11a8.5 8.5 0 1 1 2.8 7M3 4v7h7"/>',
  filter:'<path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2"/><circle cx="15" cy="17" r="2"/>',
  info:'<circle cx="12" cy="12" r="9.2"/><path d="M12 11v5m0-9v.3"/>',
  sort:'<path d="M8 20V4L4 8m12-4v16l4-4"/>',
  ascending:'<path d="M12 20V4m-6 6 6-6 6 6"/>',
  descending:'<path d="M12 4v16m-6-6 6 6 6-6"/>',
  cube:'<path d="m12 2 9 5v10l-9 5-9-5V7Zm0 10 9-5m-9 5L3 7m9 5v10"/>',
  boxes:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  autoformer:'<path d="m12 2 10 6-10 6L2 8ZM2 12l10 6 10-6M2 16l10 6 10-6"/>',
  crossformer:'<path d="m3 8 5-5 13 13-5 5Zm0 8L16 3l5 5L8 21Z"/>',
  dlinear:'<path d="M3 19 19 3M10 21l11-11M3 12l9-9"/>',
  fedformer:'<path d="M3 10v4m4-8v12m5-16v20m5-16v12m4-8v4"/>',
  informer:'<path d="m12 2 10 19H2Zm0 9 5 10M7 21l5-10"/>',
  itransformer:'<path d="M5 4v16m7-16v16m7-16v16M2 4h6m8 16h6M9 12h6"/>',
  nonstationary_transformer:'<path d="M1.5 12h4L9 3l5 18 4-13 2 4h2.5"/>',
  patchtst:'<path d="M2 5h8v8H2zm12 6h8v8h-8zM7 13v3h7m3-5V8h-7"/>',
  timemixer:'<path d="M2 8c5-10 15 18 20 8M2 16C7 26 17-2 22 8"/>',
  timesnet:'<circle cx="12" cy="12" r="9.5"/><ellipse cx="12" cy="12" rx="4.3" ry="9.5"/><path d="M3 12h18"/>',
  github:'<path fill="currentColor" stroke="none" d="M12 1a11 11 0 0 0-3.48 21.44c.55.1.75-.24.75-.53v-2.05c-3.06.66-3.71-1.3-3.71-1.3-.5-1.26-1.22-1.6-1.22-1.6-1-.69.07-.67.07-.67 1.11.08 1.69 1.13 1.69 1.13.98 1.69 2.58 1.2 3.21.92.1-.71.39-1.2.7-1.47-2.45-.28-5.03-1.22-5.03-5.44 0-1.2.43-2.18 1.14-2.95-.12-.28-.5-1.4.1-2.91 0 0 .93-.3 3.03 1.12a10.45 10.45 0 0 1 5.5 0c2.1-1.42 3.02-1.12 3.02-1.12.61 1.51.23 2.63.12 2.91.71.77 1.14 1.75 1.14 2.95 0 4.23-2.59 5.15-5.05 5.43.4.34.75 1.02.75 2.06v2.99c0 .29.2.64.76.53A11 11 0 0 0 12 1Z"/>',
  matrix:'<path d="M3 3h18v18H3zM3 9h18M3 15h18M9 3v18M15 3v18"/><path fill="currentColor" stroke="none" d="M3 3h6v6H3zm6 12h6v6H9zm6-6h6v6h-6z"/>',
  grid:'<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M3 15h18M10 4v16"/>',
  tree:'<rect x="8" y="2" width="8" height="6" rx="1.2"/><rect x="2" y="16" width="7" height="6" rx="1.2"/><rect x="15" y="16" width="7" height="6" rx="1.2"/><path d="M12 8v4H5.5v4m6.5-4h6.5v4"/>',
  search:'<circle cx="10" cy="10" r="6.6"/><path d="m15 15 6 6"/>',
  arrow:'<path d="m9 5 7 7-7 7"/>',back:'<path d="M20 12H4m7-7-7 7 7 7"/>',
  ext:'<path d="M6 18 18 6M7 6h11v11"/>',
  copy:'<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M15 5V3H4v13h1"/>',
  zoom:'<path d="M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6"/>',
  code:'<path d="m7 7-5 5 5 5M17 7l5 5-5 5M14 4l-4 16"/>',
  clear:'<path d="m6 6 12 12m0-12L6 18"/>',
  down:'<path d="m6 9 6 6 6-6"/>',
  check:'<path d="m5 12 4 4L19 6"/>',
  link:'<path d="M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.8 1.8M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.8-1.8"/>'
};
const ic=k=>'<svg class="ic" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+icons[k]+'</svg>';
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const link=(url,title,cls='')=>'<a class="'+cls+'" href="'+esc(url)+'" target="_blank" rel="noopener">'+title+ic('ext')+'</a>';
const select=(key,opts,current,label)=>'<select aria-label="'+label+'" id="'+key+'">'+Object.entries(opts).map(([v,n])=>'<option value="'+esc(v)+'" '+(v===current?'selected':'')+'>'+esc(n)+'</option>').join('')+'</select>';
const num=d=>d.batch==='af13'?'#'+d.id.split('/')[1]:'';
const nameOf=d=>(num(d)?num(d)+' ':'')+d.name;
const badge=s=>'<span class="tag '+s+'">'+slots[s]+'</span>';
const status=d=>{
  const label=d.kind==='noop'?'透传通过':d.evidence;
  return '<span class="status '+(label.includes('失败')?'fail':d.kind==='noop'?'quiet':label.includes('通过')?'pass':'info')+'">'+esc(label)+'</span>';
};
const codeUrl=d=>base+'/blob/'+data.rev+'/'+d.folder+'/'+d.code+'#L'+d.lines.join('-L');
const main=$('#main');
$('#repo').innerHTML=link(base+'#readme',ic('book')+'项目说明','docs')+
  link(base,ic('github')+'<span>GitHub</span>','github');
$('#repo .github').setAttribute('aria-label','GitHub');
$('#footer').innerHTML='<span>TSCOMP</span>'+link(base+'/tree/'+data.rev,'版本 '+esc(data.rev.slice(0,7)),'commit')+
  link(base+'/blob/'+data.rev+'/NOTICE.md','论文与图片来源');
const toTop=$('#toTop');
toTop.innerHTML=ic('ascending');
toTop.onclick=()=>{
  scrollTo(0,0);
  $('#brand').focus({preventScroll:true});
};
new IntersectionObserver(([entry])=>{toTop.hidden=entry.isIntersecting},
  {rootMargin:'450px 0px 0px'}).observe($('.top'));

function syncTheme(){
  const dark=document.documentElement.dataset.theme==='dark',button=$('#theme');
  button.innerHTML=ic(dark?'sun':'moon');
  button.title='切换'+(dark?'浅':'深')+'色模式';
  button.setAttribute('aria-label',button.title);
}
syncTheme();
$('#theme').onclick=()=>{
  const html=document.documentElement;
  html.dataset.theme=html.dataset.theme==='dark'?'light':'dark';
  try{localStorage.setItem('tscomp-theme',html.dataset.theme)}catch{}
  syncTheme();
};

function masthead(query,placeholder,archive=false){
  const heading=archive?'旧版组件池':'时序模型组件池';
  const intro=archive?'查看模型粗拆记录与 Autoformer 的历史细拆实验。':
    '按模型或机制查找组件，对照论文原图与代码实现。';
  const sections=Object.entries(slots).map(([key,name])=>
    '<button data-peak="'+key+'" aria-pressed="false" title="按'+name+'筛选">'+
    '<span>'+name+'</span><b></b></button>').join('');
  return '<div class="masthead"><div class="intro"><h1>'+heading+'</h1><p>'+intro+'</p>'+
    searchBox(query,placeholder)+'</div>'+
    '<slot-landscape role="group" aria-label="按槽位筛选及各槽位数量">'+
      '<canvas aria-hidden="true"></canvas>'+sections+
    '</slot-landscape></div>';
}
function updateLandscape(list,slot,archive=false){
  const counts=Object.keys(slots).map(key=>list.filter(r=>archive?r.slots.includes(key):r.slot===key).length);
  $('slot-landscape').update(counts,slot);
}
const sidebar=()=>'<aside aria-label="按来源模型筛选"><h2>来源模型<small>'+models.size+'</small></h2><div id="models"></div></aside>';
function modelList(attr,selected,count){
  return [['','全部模型'],...models].map(([k,v])=>
    '<button data-'+attr+'="'+k+'" aria-pressed="'+((selected||'')===k)+'">'+ic(k||'boxes')+
    '<span>'+esc(v)+'</span><small>'+count(k)+'</small></button>').join('');
}
const searchBox=(q,placeholder)=>'<label class="query">'+ic('search')+
  '<input id="q" type="search" autocomplete="off" aria-label="搜索组件" aria-keyshortcuts="/" placeholder="'+placeholder+'" value="'+esc(q)+'"><kbd>/</kbd></label>';
let timer;
function toast(text){
  clearTimeout(timer); $('#toast').textContent=text;$('#toast').hidden=false;
  timer=setTimeout(()=>$('#toast').hidden=true,2500);
}
let state={}, current=null, lastFocus='', epoch=0;
const filters=['view','batch','model','slot','q','hide','result','depth'];
const getView=()=>state.view==='tree'?'tree':'table';
const openModels=new Set(['autoformer']);
const saved={table:0,tree:0};
function hashFor(path,extras={}){
  const query=new URLSearchParams();
  for(const k of filters) if(state[k]) query.set(k,state[k]);
  for(const [k,v] of Object.entries(extras)) if(v) query.set(k,v);
  return '#'+path+(query.size?'?'+query:'');
}
const replace=url=>history.replaceState(history.state,'',url);
function go(url,from=null){history.pushState({from},'',url);route()}
function poolLink(){return hashFor('archive',lastFocus?{selected:lastFocus,at:state.at}:{})}
function enter(id,params={}){
  saved[getView()]=scrollY;
  lastFocus=id;
  replace(poolLink());
  go(hashFor('item/'+id,{mode:'native',...params}),'pool');
}
function back(){
  if(history.state?.from==='pool')history.back();
  else {replace(poolLink());route()}
}
function match(row,except=''){
  const q=(state.q||'').trim().toLowerCase();
  if(state.batch && state.batch!==row.batch)return false;
  if(except!=='model'&&state.model && state.model!==row.model)return false;
  if(except!=='slot' && state.slot && !row.slots.includes(state.slot))return false;
  if(state.hide==='1' && row.kind==='noop')return false;
  if(state.result==='fail'&&!row.evidence.includes('失败'))return false;
  if(state.result==='noop'&&row.kind!=='noop')return false;
  if(state.result==='pass'&&!row.evidence.includes('通过'))return false;
  if(/^#\d+$/.test(q))return num(row)===q;
  return [nameOf(row),row.title,row.paper,row.role,row.code,row.model,...(row.units||[]).map(u=>u.label),...row.slots,...row.slots.map(s=>slots[s])].join(' ').toLowerCase().includes(q);
}
function group(d){
  return d.batch==='af13'?'历史细拆':'粗拆 · '+(d.units.length?d.units.length+' 个关键步骤':'透传');
}
function tabs(){
  return '<div class="segments" aria-label="视图">'+['table','tree'].map((v,i)=>'<button data-view="'+v+'" aria-pressed="'+(v===getView())+'">'+ic(i?'tree':'grid')+(i?'结构图':'组件表')+'</button>').join('')+'</div>';
}
function renderPool(){
  document.title='旧版存档 · TSCOMP';
  current=null;main.removeAttribute('tabindex');
  main.innerHTML=masthead(state.q,'搜索名称、职责、论文或 #编号',true)+'<section class="layout">'+sidebar()+'<section class="results">'+
    '<div class="title"><h2>组件定义 <small id="total"></small></h2>'+tabs()+'</div>'+
    '<div class="filters">'+
    select('model',{'':'全部模型',...Object.fromEntries(models)},state.model,'模型')+
    select('batch',{'':'全部批次',coarse:'十模型粗拆',af13:'历史拆解'},state.batch,'批次')+
    select('slot',{'':'全部板块',...slots},state.slot,'板块')+
    select('result',{'':'全部结果',pass:'L1 通过',fail:'检查失败',noop:'透传'},state.result,'结果')+'</div>'+
    '<div class="meta"><div id="counts" aria-live="polite"></div><label><input id="hide" type="checkbox" '+(state.hide==='1'?'checked':'')+'> 隐藏透传</label><button class="plain" data-reset>重置</button></div>'+
    '<div id="items"></div></section></section>';
  for(const k of filters.slice(1).filter(key=>key!=='depth')){
    const input=$('#'+k);
    input.oninput=()=>{if(k==='q'||k==='batch')delete state.depth;state[k]=k==='hide'?(input.checked?'1':''):input.value;updatePool()};
  }
  updatePool();
  requestAnimationFrame(()=>{
    if(current)return;
    const targets=$$('#items [data-id]').filter(x=>x.dataset.id===lastFocus);
    const target=targets.find(x=>x.dataset.at===state.at)||targets[0];
    scrollTo(0,saved[getView()]);
    if(target){
      target.focus({preventScroll:true});
      const rect=target.getBoundingClientRect();
      if(rect.top<55||rect.bottom>innerHeight)target.scrollIntoView({block:'center'});
    }
  });
}
// Functional containment in the archived definitions. The original classes
// implement internals inline. A path is not a Python call or a split event.
const archivePaths={
  preprocessing:[[2],[1]],embedding_tokenization:[[3]],
  encoder:[[8],[6],[4,1,5]],decoder:[[10],[9],[4,1,5]],
  postprocessing:[[11,12,13]]
};
function historyBranch(slot,ids,marker){
  const levels=archivePaths[slot];
  const isStack=levels.length===3;
  const labels=isStack?['堆栈','堆栈内的单层','单层内部']:slot==='preprocessing'?['初始化','直接调用']:['任务组件'];
  const part=(n,i)=>{
    const row=byID.get('af13/'+n);
    const content='<em>#'+n+'</em>'+esc(row.role);
    if(ids.has(row.id))return '<button '+marker(row)+' data-kind="af13" data-at="'+slot+'" title="'+esc(nameOf(row))+'">'+content+'</button>';
    // Keep the chain visible as context when only the leaf matches.
    return i<levels.length-1&&levels[i].length===1?'<span class="ancestor">'+content+'</span>':'';
  };
  let last=levels.findLastIndex(group=>group.some(n=>ids.has('af13/'+n)));
  if(isStack&&ids.has("af13/7"))last=Math.max(last,0);
  if(last<0)return '';
  return '<div class="lineage"><small>历史细拆</small>'+levels.slice(0,last+1).map((group,i)=>{
    let chain=group.map(n=>part(n,i)).join('');
    if(isStack&&i===0&&ids.has('af13/7'))chain+='<small>堆栈末端</small>'+part(7,i);
    return chain?'<div class="stage"><small>'+labels[i]+'</small>'+chain+'</div>':'';
  }).join('')+'</div>';
}
function treeModel(model,title,items,marker,hitCount){
  const ids=new Set(items.map(i=>i.id));
  const all=rows.filter(i=>i.model===model&&i.batch==='coarse');
  const total=all.reduce((n,row)=>n+row.units.length,0);
  const hasArchive=items.some(i=>i.batch==='af13');
  const hasSlots=items.some(i=>i.batch==='coarse');
  const counts=hasSlots?'5 个槽位 · '+total+' 个关键步骤':'';
  let html='<details class="branch" data-group="'+model+'" '+(openModels.has(model)||state.model||hitCount<=13?'open':'')+'><summary>'+ic('arrow')+esc(title)+
    '<span class="tree-count">'+counts+(hasArchive?(hasSlots?' · ':'')+'独立细拆 13 项':hasSlots&&model!=='autoformer'?' · 暂无独立细拆记录':'')+'</span><small>命中 '+ids.size+' 项</small></summary>';
  html+='<div class="trunk"><div class="levelhead"><b>第 1 层　模型槽位</b><b>第 2 层　槽内步骤'+(hasArchive?'与历史细拆':'')+'</b></div>';
  for(const parent of all){
    const s=parent.slots[0], own=ids.has(parent.id);
    if((state.slot&&s!==state.slot)||!items.some(i=>i.slots.includes(s)))continue;
    const title=own?'<button '+marker(parent)+' data-kind="coarse" title="'+esc(parent.name)+'">'+esc(parent.role)+ic('arrow')+'</button>':'';
    const parts=own?parent.units.map((unit,i)=>'<button data-unit="'+parent.id+'" data-index="'+i+'" class="'+(unit.label.includes('中断')?'interrupted':'')+'" title="在拆解图中定位'+esc(unit.label)+'">'+esc(unit.label)+'</button>').join(''):'';
    html+='<div class="limb"><div class="parent"><button class="slot" data-slot="'+s+'" aria-label="筛选'+slots[s]+'">'+badge(s)+'</button>'+title+'</div><div class="children">'+
      (own?'<div class="computations"><small>'+(parts?parent.units.length+' 个步骤':'透传')+'</small>'+(parts||'<span>预测路径没有独立计算</span>')+'</div>':'')+
      (hasArchive?historyBranch(s,ids,marker):'')+'</div></div>';
  }
  if(hasArchive)html+='<p class="tree-note">虚线框按历史定义的功能范围排列。堆栈和单层在各自文件内实现，同一编号可在多处出现。#12、#13 属于非预测任务。</p>';
  return html+'</div></details>';
}

function updatePool(){
  const hits=rows.filter(r=>match(r));
  updateLandscape(rows.filter(r=>match(r,'slot')),state.slot,true);
  if(lastFocus&&!hits.some(r=>r.id===lastFocus)){lastFocus='';toast('当前组件已被筛掉')}
  if(hits.length===1)lastFocus=hits[0].id;
  if(lastFocus)openModels.add(byID.get(lastFocus).model);
  replace(poolLink());
  $('#total').textContent=hits.length;
  const count=k=>rows.filter(d=>match(d,'model')&&(!k||d.model===k)).length;
  $('#models').innerHTML=modelList('model',state.model,count);
  const coarse=hits.filter(r=>r.batch==='coarse');
  $('#counts').innerHTML='<b>'+new Set(hits.map(r=>r.model)).size+' 个模型</b><i></i>粗拆 '+coarse.length+' 项<i></i>历史 '+(hits.length-coarse.length)+' 项'+(coarse.length?'<i></i>L1 通过 '+coarse.filter(r=>r.evidence==='L1 通过').length+' / '+coarse.length:'');
  const el=$('#items');
  if(!hits.length){el.innerHTML='<div class="empty"><strong>没有匹配的组件</strong><p>可移除一项筛选条件，或返回完整组件池。</p><button data-reset>清除筛选</button></div>';return}
  const marker=d=>'data-id="'+d.id+'" '+(lastFocus===d.id?'class="selected"':'');
  if(getView()==='table'){
    el.innerHTML='<table><thead><tr><th>组件定义</th><th>来源模型</th><th>所属板块</th><th>位置</th><th>验证证据</th><th></th></tr></thead><tbody>'+
      hits.map(d=>'<tr '+(lastFocus===d.id?'class="active"':'')+'><td><button '+marker(d)+'><span class="role">'+(num(d)?'<em>'+num(d)+'</em>':'')+esc(d.role)+'</span><code>'+esc(d.name)+'</code></button></td><td>'+esc(d.title)+'<small>'+group(d)+'</small></td><td><div class="tags">'+d.slots.map(badge).join('')+'</div></td><td>'+d.locations+'</td><td>'+status(d)+(d.caveat?'<small>'+esc(d.caveat)+'</small>':'')+'</td><td>'+ic('arrow')+'</td></tr>').join('')+'</tbody></table>';
  } else {
    const shallow=state.depth==='1'&&coarse.length>0;
    el.classList.toggle('shallow',shallow);
    let markup='<div class="treehead"><div><b>结构分两层展示</b>点击槽内步骤可在拆解图中定位。<br>层级按代码结构整理，实验未记录拆解轮次。L1、L2 是验证等级。</div>'+
      (coarse.length?'<div class="segments" aria-label="结构深度"><button data-depth="1" aria-pressed="'+shallow+'">只看第 1 层</button><button data-depth="2" aria-pressed="'+(!shallow)+'">展开第 2 层</button></div>':'')+'</div>';
    for(const [k,title] of models){
      const items=hits.filter(r=>r.model===k);
      if(items.length)markup+=treeModel(k,title,items,marker,hits.length);
    }
    el.innerHTML=markup;
    for(const node of $$('.branch')) node.ontoggle=()=>{if(node.isConnected)node.open?openModels.add(node.dataset.group):openModels.delete(node.dataset.group)};
  }
}

const promises=new Map();
function loadPack(key){
  if(window.packs[key])return Promise.resolve(window.packs[key]);
  if(!promises.has(key))promises.set(key,new Promise((resolve,reject)=>{
    const s=document.createElement('script');
    s.onload=()=>resolve(window.packs[key]);
    s.onerror=()=>{promises.delete(key);s.remove();reject(Error('资源加载失败'))};
    s.src=data.packs[key]||data.tier.packs[key];document.head.append(s);
  }));
  return promises.get(key);
}
// Keep in-page reading shortcuts independent of the shareable component hash.
function readingNav(archive=false){
  const back=archive?'data-back':'data-return-tier';
  return '<div class="detailNav"><button class="plain" '+back+' title="返回组件池">'+ic('back')+'<span>返回组件池</span></button>'+
    '<nav aria-label="页内导航">'+
    '<button data-section="source" aria-current="location">论文<span>原图</span></button>'+
    '<button data-section="architecture">架构<span>对比</span></button>'+
    '<button data-section="checks">验证<span>记录</span></button></nav>';
}
function syncReadingNav(){
  const nav=$('.detailNav');
  if(!nav)return;
  const top=nav.offsetHeight+36;
  const check=$('#checks').getBoundingClientRect().top;
  // The last section can be shorter than the remainder of the viewport.
  const atEnd=scrollY>0&&scrollY+innerHeight>=document.documentElement.scrollHeight-2;
  const current=check<=top||atEnd?'checks':
    $('#architecture').getBoundingClientRect().top<=top?'architecture':'source';
  if(current!==nav.dataset.visibleSection){
    nav.dataset.visibleSection=current;
    for(const button of nav.querySelectorAll('[data-section]')){
      if(button.dataset.section===current)button.setAttribute('aria-current','location');
      else button.removeAttribute('aria-current');
    }
  }
}
window.addEventListener('scroll',syncReadingNav,{passive:true});
window.addEventListener('resize',syncReadingNav);
const zoomBtn=(key,label='放大')=>'<button class="plain" data-zoom="'+key+'">'+ic('zoom')+label+'</button>';
const siteBtn=(site,active)=>'<button class="site" data-site="'+site.id+'" aria-pressed="'+(site===active)+'"><b>'+site.id+'</b>'+esc(site.label)+'</button>';
let d,m,r,site,layer,mode,independent;
function showDetail(){
  document.title=nameOf(d)+' · '+d.title+' · TSCOMP';
  main.innerHTML='<article>'+readingNav(true)+'<div class="actions">'+
    '<button data-locate="table" title="组件表">'+ic('grid')+'<span>组件表</span></button>'+
    '<button data-locate="tree" title="结构图">'+ic('tree')+'<span>结构图</span></button>'+
    '<button data-share title="复制链接">'+ic('link')+'<span>复制链接</span></button></div></div>'+
    '<div class="heading"><div><h1>'+(num(d)?'<em>'+num(d)+'</em>':'')+esc(d.role)+'</h1><code>'+esc(d.name)+'</code></div>'+link(codeUrl(d),ic('code')+'拆解代码','button')+'</div>'+
    '<div class="facts"><b>'+esc(d.title)+' / '+batchNames[d.batch]+'</b>'+d.slots.map(badge).join('')+(d.batch==='af13'?'<span>跨批次功能对照</span>':'')+'<span>轮次未记录</span><span id="task"></span>'+status(d)+'</div>'+
    '<div id="trail"></div>'+
    '<section id="source"><div class="sectionhead"><h2>组件来源</h2>'+link(m.paper.url+(m.paper.page?'#page='+m.paper.page:''),'论文原文')+link(m.paper.project,'作者项目')+'</div>'+
    '<p class="paper-title">'+esc(m.paper.title)+'</p>'+
    '<div class="paperbox"><div class="plateTitle"><b>'+esc(m.name)+' · '+(d.model==='crossformer'?'作者原图':'论文原图')+'</b>'+
    '<span>'+esc(m.paper.ref)+' · 第 '+m.paper.page+' 页</span>'+zoomBtn('paper')+'</div>'+
    '<div class="sourceGrid"><div id="paper" class="plot"></div><div class="insight"><h3>架构创新</h3><p>'+esc(m.paper.insight).replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>')+'</p>'+
    '<div id="paperCaption"></div></div></div></div></section>'+
    '<section id="architecture"><div class="sectionhead"><h2>架构对比</h2><div class="segments">'+['native','assembled'].map((v,i)=>'<button data-mode="'+v+'">'+(i?'拆解模式':'原版模式')+'</button>').join('')+'</div></div>'+
    '<div class="comparator"><div id="selectors"></div><div class="plates"><div class="overview"><div class="plateTitle"><b id="modelHeading"></b>'+zoomBtn('model','放大整图')+'</div><div id="model" class="plot"></div></div>'+
    '<div class="detail"><div class="plateTitle"><b id="focusHeading"></b>'+zoomBtn('focus','放大局部')+'</div><div id="unitNav"></div><div class="focusStage"><div class="spaceAbove"></div><div class="focusBody"><div id="focus" class="plot"></div><div id="variant"></div></div><div class="spaceBelow"></div></div></div></div>'+
    '<div class="loc"><div id="ref"></div><div id="path"></div></div></div><p class="note"><b>边界说明</b> '+esc(r.note)+'</p><details id="steps"><summary>查看计算步骤与输入输出</summary><div></div></details></section>'+
    '<section id="checks"><h2>验证证据</h2>'+evidence()+'</section>'+
    '<details class="metaDetails"><summary>实验来源、配置与文件定位</summary><div>'+
    '<p>批次 <code>'+esc(m.run)+'</code> · '+kindNames[d.kind]+'</p>'+
    '<p>原模型 <code>'+esc(m.paper.source)+'</code> · SHA-256 <code>'+esc(m.paper.digest)+'</code></p>'+
    '<p>拆解实现 '+link(codeUrl(d),esc(d.code)+' · '+d.lines.join('–')+' 行')+'</p>'+
    '<p>验证报告 <code>'+esc(m.report)+'</code>　'+link(base+'/blob/'+data.rev+'/'+d.folder+'/manifest.json','查看公开记录')+'</p>'+
    '<p>以下为预测'+(d.batch==='af13'?'报告':'验证脚本')+'配置。其他任务只展示静态计算。</p><pre>'+esc(JSON.stringify(m.config,null,2))+'</pre></div></details>'+
    '<div class="end"><button data-back>'+ic('back')+'返回组件池</button><a href="#pool">查看全部组件</a></div></article>';
  paint();
}
const shape=v=>v?'['+v.join(', ')+']':'未产生';
const metric=v=>v===0?'0':v==null?'未产生':v.toExponential(3);
function points(list){
  if(!list?.length)return '';
  return '<div class="metrics">'+list.map(c=>'<div><strong>'+esc(c.checkpoint||'输出')+'</strong><span>预期 '+shape(c.expected_shape)+'</span><span>实测 '+shape(c.got_shape)+'</span><span>最大绝对差 '+metric(c.max_abs)+'</span></div>').join('')+'</div>';
}
function record(title,ok,text,checks){
  return '<div class="record"><div><b>'+esc(title)+'</b><span class="status '+(ok?'pass':'fail')+'">'+(ok?'通过':'失败')+'</span></div>'+text+points(checks)+'</div>';
}
function evidence(){
  if(d.batch==='af13'){
    if(!r.tests.length)return '<p class="note">历史批次未记录该任务的数值检查或整模装配。</p>';
    return r.tests.map(t=>{
      const label=t.id.split('_')[0];
      const msg=label==='Test0b'?'未修补版 · 独立形状检查。输入来自捕获的编码嵌入，不能作为解码器的原位结果。':
        label==='Test0'?'未修补版 · 独立检查。'+t.raw_error:
        label==='TestF'?'整模预测。#4、#5 使用内存修补版。参与回装不等于该组件单独通过。':t.formula;
      return record(label,t.all_pass,'<p>'+esc(msg)+'</p>',t.expected_shape?[t]:t.checks);
    }).join('');
  }
  const l=r.l1,all=m.l2,adapted=all.with_adapter_allclose===true;
  let html=record('L1 · 逐槽位',l.verdict==='PASS',
    [d.kind==='noop'?'指定任务下透传':null,d.caveat,l.error,l.note,l.weights?'权重映射 '+l.weights.mapped+' / '+l.weights.total:null].filter(Boolean).map(v=>'<p>'+esc(v)+'</p>').join(''),
    adapted && l.verdict==='FAIL'?[]:l.checks);
  html+=record('L2 · 所属模型回装',all.allclose,all.error?'<p>'+esc(all.error)+'</p>':'',all.expected_shape?[all]:[]);
  if(adapted)html+=record('额外裁剪适配 · 所属模型',true,'<p>投影前裁剪至原变量数。整模最大绝对差 '+metric(all.with_adapter_max_abs)+'</p>',l.verdict==='FAIL'?l.checks:[]);
  return html;
}
function inline(svg,key){
  // Namespace marker IDs so several figures and the zoom dialog can coexist.
  return svg.replace(/id="parr-/g,'id="'+key+'-parr-').replace(/url\(#parr-/g,'url(#'+key+'-parr-');
}
function markNodes(id,paper=false){
  const pane=$('#'+id), active=paper?site.regions:site[mode].nodes;
  for(const el of pane.querySelectorAll('[data-node-id]')){
    el.classList.remove('chosen','related');
    const node=el.dataset.nodeId;
    const hits=r.sites.filter(s=>(paper||s.task===site.task)&&(paper?s.regions:s[mode].nodes).includes(node));
    if(!hits.length)continue;
    const picked=active.includes(node);
    el.classList.add(picked?'chosen':'related');
    if(!paper && d.kind==='span'&&mode==='assembled')el.classList.add('span');
    const target=hits.includes(site)?site:hits[0];
    if(paper||target!==site||hits.length>1){
      el.setAttribute('tabindex','0');el.setAttribute('role','button');
      el.setAttribute('aria-label','定位 '+target.id+' '+target.label);
      el.dataset.point=target.id;
      el.onkeydown=ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();setSite(target.id,paper)}};
    }
  }
}
function contextPath(unit){
  const slot=d.id==='af13/1'?(site.id==='A'?'preprocessing':site.id<'D'?'encoder':'decoder'):
             d.slots.length>1&&site.id!=='A'?'decoder':d.slots[0];
  const parts=[esc(d.title),esc(slots[slot])];
  if(d.batch==='af13'){
    for(const stage of archivePaths[slot]){
      if(stage.includes(Number(d.id.split('/')[1])))break;
      const ancestor=byID.get('af13/'+stage[0]);
      if(!ancestor||d.id==='af13/7'&&parts.length>2)break;
      parts.push('<button class="plain" data-parent="'+ancestor.id+'">'+num(ancestor)+' '+esc(ancestor.role)+'</button>');
    }
  }
  parts.push(esc(num(d)+' '+d.role));
  if(unit)parts.push('<b>'+esc(unit.label)+'</b>');
  return '<strong>'+(d.batch==='af13'?'历史功能位置':'拆解位置')+'</strong>'+parts.join(ic('arrow'));
}
function paint(){
  const graph=m.graphs[site.task], orig=mode==='native', hist=d.batch==='af13';
  const variant=!orig&&independent&&site.independent?'independent':mode;
  const local=site[variant];
  const stand=d.kind==='standalone';
  const primary=orig?m.name+' · 原模型':stand?'独立接口 · 未记录整模接线':hist?'TestF · 叶子组件装配':m.name+' · 组件装配';
  const suffix=site.layers>1?' · 第 '+layer+' 层':'';
  const patched=['af13/4','af13/5'].includes(d.id);
  const rev=orig?'原生计算':variant==='independent'?'独立定义 · 原文件':stand?'独立组件':patched?'TestF · 修补版':d.kind==='span'?'叶子实现 · 未调用该类':'拆解实现';
  $('#task').textContent=tasks[site.task]+(site.task==='forecast'?' · '+m.config.seq_len+' → '+m.config.pred_len:' · 静态分支');
  if(!$('#paper svg')){
    $('#paper').innerHTML=inline(m.svg[m.paper.map],'paper');
    const svg=$('#paper svg'), bitmap=document.createElementNS(svg.namespaceURI,'image');
    bitmap.setAttribute('href',m.paper.image);
    bitmap.setAttribute('width','100%');
    bitmap.setAttribute('height','100%');
    svg.querySelector('title').after(bitmap);
    // The paper prints the two FFNs with the same label. Keep A/B anchored
    // to the real crop, including when the whole figure is enlarged.
    if(d.id==='af13/5'){
      for(const pos of r.sites){
        const g=svg.querySelector('[data-node-id="'+pos.regions[0]+'"]');
        const box=g.querySelector('rect').getBBox();
        const size=svg.viewBox.baseVal.width*.026;
        const tag=document.createElementNS(svg.namespaceURI,'g');
        tag.setAttribute('class','paperBadge');
        tag.setAttribute('transform','translate('+box.x+' '+(box.y-size-4)+') scale('+size/20+')');
        tag.innerHTML='<path d="M0 0h20v20H0Z"/><text x="10" y="15" text-anchor="middle" font-size="14" font-weight="700">'+pos.id+'</text>';
        g.append(tag);
      }
    }
  }
  markNodes('paper',true);
  $('#paperCaption').innerHTML=site.regions.length?
    '<span>'+(d.id==='coarse/informer/embedding_tokenization'?'框选对应输入，图中未单列嵌入层':'蓝框标出对应的功能区域')+'</span>'+r.sites.map(s=>siteBtn(s,site)).join(''):
    '<span>'+(stand?'论文预测架构未展示该任务分支':d.kind==='noop'?'当前任务无独立计算，论文未单列':'论文未单列这一计算')+'，下方可查看源码位置。</span>';
  $$('[data-mode]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.mode===mode));
  $('#selectors').innerHTML='<span class="label">位置</span>'+r.sites.map(s=>siteBtn(s,site)).join('')+
    (site.layers>1?select('layer',Object.fromEntries(Array.from({length:site.layers},(_,i)=>[i+1,'网络第 '+(i+1)+' 层'])),String(layer),'层号'):'')+'<span class="read">nn_viz　↑ 自下向上读图</span>';
  if($('#layer'))$('#layer').onchange=ev=>{layer=Number(ev.target.value);paint();$('#layer').focus({preventScroll:true})};
  $('#modelHeading').textContent=primary;
  $('#focusHeading').textContent=site.label+suffix+' · '+rev;
  $('#model').innerHTML=inline(m.svg[graph[mode]],'model');
  $('#focus').innerHTML=inline(m.svg[local.detail],'detail');
  markNodes('model');
  const unit=variant==='assembled'&&d.units?.find(u=>u.site===site.id&&u.step===Number(state.step));
  $('#trail').innerHTML=contextPath(unit);
  $('#unitNav').innerHTML=variant==='assembled'&&d.units?.length?
    '<span>槽内步骤</span>'+d.units.map((u,i)=>'<button data-jump="'+i+'" aria-pressed="'+(u===unit)+'">'+esc(u.label)+'</button>').join(''):'';
  const pointer=unit && $('#focus [data-step="'+unit.step+'"]');
  if(pointer){
    pointer.classList.add('landmark');
    $('#focusHeading').textContent+=' · '+unit.label;
  }
  const overview=$('#model svg'), bounds=overview.viewBox.baseVal;
  const boxes=$$('#model .chosen').map(n=>n.getBBox());
  const center=(Math.min(...boxes.map(b=>b.y))+Math.max(...boxes.map(b=>b.y+b.height)))/2;
  const bias=Math.min(.92,Math.max(.08,(center/bounds.height-.2)/.6));
  $('.spaceAbove').style.flexGrow=bias;
  $('.spaceBelow').style.flexGrow=1-bias;
  overview.style.maxWidth=Math.round(Math.min(bounds.width*1.18,655*bounds.width/bounds.height))+'px';
  $('#variant').innerHTML=!orig&&site.independent?'<button data-toggle="raw">'+(independent?'返回 TestF 实际装配':'查看独立定义'+(patched?'（未修补）':''))+'</button>':'';
  const path=stand?'此任务无整模装配记录':hist?'TestF · '+m.verifier+' 389–400 行':(m.wrapper?m.wrapper[0]+' · '+m.wrapper[1]+' 行':'验证脚本回装')+'　L2 '+m.l2_spans.map(x=>x.join('–')).join('、')+' 行';
  $('#ref').innerHTML='<b>'+esc(rev)+'</b>　<code>'+esc(local.source)+'</code>　'+(orig?zoomBtn('trace','查看源码解析图'):link(codeUrl(d),'打开组件文件'));
  let layerInfo='';
  if(hist && ['af13/4','af13/5','af13/6','af13/9'].includes(d.id)){
    const encoder=site.layers>1;
    layerInfo=variant==='independent'&&patched?'　·　原始独立检查仅使用编码器第 1 层权重，其他位置为静态推导':'　·　权重来源 '+(encoder?'encoder.attn_layers.'+(layer-1):'decoder.layers.0');
  }else if(d.model==='crossformer' && d.slots[0]==='decoder'){
    layerInfo='　·　本层取 E'+(layer-1)+' 作 K / V，长度 '+[8,8,4][layer-1];
  }else if(site.layers>1)layerInfo='　·　重复层索引 '+(layer-1)+'（从 0 开始）';
  $('#path').textContent=(orig?'nn_viz 源码解析与人工核对 · '+m.paper.source:path)+layerInfo+'　·　形状由代码推导，波形和网格为示意'+(!orig&&d.kind==='span'?'。左侧为叶子装配范围，独立实现只在右侧展示。':'');
  $('#steps div').innerHTML='<ol>'+local.steps.map(s=>'<li>'+esc(s)+'</li>').join('')+'</ol>'+
    (r.interface?'<h3>拆解时声明的接口</h3>'+r.interface.map(s=>'<p>'+esc(s)+'</p>').join(''):'');
  replace(hashFor('item/'+d.id,{task:site.task,site:site.id,layer,mode,step:unit?.step,raw:variant==='independent'?'1':''}));
  main.dataset.ready=d.id;
}
function setSite(key,jump=false){
  const next=r.sites.find(s=>s.id===key);
  if(!next)return;
  if(site!==next){delete state.step;site=next;layer=1;independent=false}
  paint();
  if(jump)$('#architecture').scrollIntoView({block:'start'});
  $('#selectors [aria-pressed=true]').focus({preventScroll:true});
}
async function route(){
  const token=++epoch;
  delete main.dataset.ready;
  if($('#zoom').open)$('#zoom').close();
  const [path,q]=location.hash.slice(1).split('?');
  state=Object.fromEntries(new URLSearchParams(q||''));
  const archiveBookmark=path==='pool'&&!state.set&&(state.batch||byID.has(state.selected)||/^#\d+$/.test(state.q||''));
  const archive=path==='archive'||path.startsWith('item/')||archiveBookmark;
  for(const item of $$('#primary a')){
    if(item.hash===(archive?'#archive':'#pool'))item.setAttribute('aria-current','page');
    else item.removeAttribute('aria-current');
  }
  if(!archive){
    current=null;
    return tierUI.route(path,state,token);
  }
  main.className='';
  delete main.dataset.origin;delete main.dataset.number;
  const id=path.startsWith('item/')?path.slice(5):null;
  if(!id){
    lastFocus=byID.has(state.selected)?state.selected:'';
    renderPool();return;
  }
  lastFocus=id;current=id;d=byID.get(id);
  scrollTo(0,0);
  if(!d){main.innerHTML='<div class="empty">找不到这个组件。<a href="#pool">返回组件池</a></div>';return}
  main.innerHTML='<div class="empty" role="status">正在打开 '+esc(d.name)+'…</div>';
  try{
    const loaded=await loadPack(d.pack);
    if(token!==epoch)return;
    m=loaded;r=m.definitions.find(x=>x.id===id);
    mode=state.mode==='assembled'?'assembled':'native';
    site=r.sites.find(s=>s.id===state.site)||r.sites.find(s=>s.task===state.task)||r.sites[0];
    layer=Math.min(site.layers,Math.max(1,parseInt(state.layer,10)||1));
    independent=mode==='assembled'&&state.raw==='1'&&!!site.independent;
    showDetail();syncReadingNav();
    if($('#focus .landmark'))requestAnimationFrame(()=>$('#focus .landmark')?.scrollIntoView({block:'center'}));
    if((state.site&&site.id!==state.site)||(state.task&&state.task!==site.task))toast('该位置已更新，请重新选择');
    main.setAttribute('tabindex','-1'); main.focus({preventScroll:true});
  }catch(e){
    if(token!==epoch)return;
    console.error(e);
    main.innerHTML='<div class="empty"><p>图示加载失败 · '+esc(d.name)+'</p><button data-retry>重新加载</button> <button data-back>返回组件池</button> '+link(codeUrl(d),'查看实现')+'</div>';
  }
}
const dialog=$('#zoom'), sheet=$('#sheet');
let scale=1,drag=null;
function scaleTo(value,anchor){
  const svg=sheet.querySelector('svg');
  const old=svg.getBoundingClientRect(),box=sheet.getBoundingClientRect();
  const x=anchor?.clientX??(box.left+box.width/2);
  const y=anchor?.clientY??(box.top+box.height/2);
  const fx=(x-old.left)/old.width,fy=(y-old.top)/old.height;
  scale=value===1?1:Math.max(.6,Math.min(7,scale*value));
  const v=svg.viewBox.baseVal;
  svg.style.width=Math.max(1,Math.min(sheet.clientWidth-32,(sheet.clientHeight-32)*v.width/v.height)*scale)+'px';
  const next=svg.getBoundingClientRect();
  if(value===1)sheet.scrollTo(0,0);
  else sheet.scrollBy(next.left+fx*next.width-x,next.top+fy*next.height-y);
  sheet.classList.toggle('pannable',sheet.scrollWidth>sheet.clientWidth||sheet.scrollHeight>sheet.clientHeight);
  $('#zoomPercent').textContent=Math.round(scale*100)+'%';
}
sheet.ondblclick=ev=>scaleTo(scale>1?1:2.4,ev);
sheet.onpointerdown=ev=>{
  if(ev.pointerType==='touch'||ev.button!==0||!sheet.classList.contains('pannable')||!ev.target.closest('svg'))return;
  ev.preventDefault();
  drag={x:ev.clientX+sheet.scrollLeft,y:ev.clientY+sheet.scrollTop,id:ev.pointerId};
  sheet.setPointerCapture(ev.pointerId);
  sheet.classList.add('dragging');
};
sheet.onpointermove=ev=>{
  if(drag?.id===ev.pointerId)sheet.scrollTo(drag.x-ev.clientX,drag.y-ev.clientY);
};
sheet.onlostpointercapture=()=>{drag=null;sheet.classList.remove('dragging')};
dialog.onkeydown=ev=>{
  if(ev.ctrlKey||ev.altKey||ev.metaKey)return;
  const factor={'+':1.25,'=':1.25,'-':.8,'0':1}[ev.key];
  if(factor){ev.preventDefault();scaleTo(factor)}
};
function enlarge(key){
  const heading={paper:'论文架构全貌',model:$('#modelHeading').textContent,focus:$('#focusHeading').textContent,trace:'nn_viz 源码解析图 · 自动解析可能省略循环、转置或动态层'}[key];
  $('#zoom-tools').innerHTML='<strong>'+esc(heading)+'</strong><span class="zoomHint">双击缩放，放大后可拖动</span><output id="zoomPercent"></output><button aria-label="缩小" data-scale=".8">−</button><button data-scale="1">适应窗口</button><button aria-label="放大" data-scale="1.25">＋</button><button data-dismiss aria-label="关闭">'+ic('clear')+'</button>';
  const html=key==='trace'?m.svg[m.graphs[site.task].trace]:$('#'+key+' svg').outerHTML;
  sheet.innerHTML=html.replaceAll(' id="',' id="z-').replaceAll('url(#','url(#z-');
  sheet.querySelectorAll('[tabindex]').forEach(el=>{el.removeAttribute('tabindex');el.removeAttribute('role');delete el.dataset.point});
  sheet.querySelector('svg').removeAttribute('style');
  dialog.showModal();scaleTo(1);sheet.scrollTo(0,0);
}
window.addEventListener('resize',()=>{if(dialog.open)scaleTo(1)});
dialog.onclose=()=>$('#sheet').replaceChildren();
document.addEventListener('click',async ev=>{
  const el=ev.target.closest('button,[data-point],tr');
  if(!el)return;
  const a=el.dataset;
  if('dismiss' in a)dialog.close();
  else if(a.scale)scaleTo(Number(a.scale));
  else if(a.zoom)enlarge(a.zoom);
  else if(a.section){
    const block=$('#'+a.section);
    block.tabIndex=-1;
    block.focus({preventScroll:true});
    block.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
  }
  else if('retry' in a)route();
  else if('share' in a){
    try{await navigator.clipboard.writeText(location.href);toast('已复制当前定位链接')}
    catch{window.prompt('复制定位链接',location.href)}
  }
  else if(main.classList.contains('tier'))return;
  else if('back' in a)back();
  else if(a.locate){if(a.locate==='tree')delete state.depth;state.view=a.locate;replace(poolLink());route()}
  else if(a.point)setSite(a.point,!!el.closest('#paper'));
  else if(a.site)setSite(a.site,!!el.closest('#paperCaption'));
  else if(a.mode){if(mode!==a.mode){delete state.step;mode=a.mode;independent=false;paint()}}
  else if(a.toggle){independent=!independent;paint();$('#variant button')?.focus({preventScroll:true})}
  else if(a.depth){
    state.depth=a.depth==='1'?'1':'';
    updatePool();
    $('#items [data-depth="'+a.depth+'"]').focus({preventScroll:true});
  }
  else if(a.view){saved[getView()]=scrollY;state.view=a.view;renderPool()}
  else if('reset' in a){state={view:getView()};lastFocus='';saved[getView()]=0;renderPool()}
  else if(a.peak){
    state.slot=a.peak===state.slot?'':a.peak;
    $('#slot').value=state.slot;
    updatePool();
  }
  else if('model' in a || 'slot' in a){
    if('model' in a)state.model=a.model;
    else state.slot=state.slot===a.slot?'':a.slot;
    saved[getView()]=0;renderPool();
  }
  else if(a.parent){
    replace(hashFor('item/'+a.parent,{mode}));route();
  }
  else if(a.jump){
    const u=d.units[Number(a.jump)];
    if(site.id!==u.site){site=r.sites.find(s=>s.id===u.site);layer=1}
    state.step=u.step;
    paint();
    $('#unitNav [aria-pressed=true]').focus({preventScroll:true});
    $('#focus .landmark').scrollIntoView({block:'nearest'});
  }
  else if(a.unit){
    delete state.at;
    const u=byID.get(a.unit).units[Number(a.index)];
    enter(a.unit,{mode:'assembled',site:u.site,step:u.step});
  }
  else if(a.id){
    const target=byID.get(a.id);
    state.at=a.at||state.slot;
    const loc=target.slots.indexOf(state.at);
    const point=target.id==='af13/1'&&state.at==='decoder'?'D':loc>0?'B':'A';
    enter(a.id,{site:point});
  }
  else if(el.tagName==='TR')el.querySelector('[data-id]')?.click();
});
window.addEventListener('keydown',ev=>{
  if(dialog.open)return;
  if(main.classList.contains('tier'))return tierUI.keyboard(ev);
  if(ev.key==='Escape'&&current)back();
  if(!current&&ev.key==='/'&&!ev.ctrlKey&&!ev.metaKey&&document.activeElement.tagName!=='INPUT'){ev.preventDefault();$('#q').focus()}
});
history.scrollRestoration='manual';
window.addEventListener('popstate',route);
route();
