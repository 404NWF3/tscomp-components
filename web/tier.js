'use strict';
// Two identities are kept throughout: the concept (slot/key) and its occurrence
// (source paper, local file number). A pool filter never changes an explicit source.
const tierUI=(()=>{
  let params, active=null, poolScroll=0, poolFocus=null, poolReturn='', openGroups=new Set(['autoformer']);
  const tier=()=>data.tier;
  const implementation=(model,n)=>tier().rows.find(x=>x.model===model&&x.number===n);
  const bindings=(model,n)=>tier().groups.filter(g=>origin(g,model)?.numbers.includes(n));
  const origin=(g,key)=>g?.origins.find(x=>x.model===key);
  const number=n=>'#'+String(n).padStart(2,'0');
  const title=k=>esc(models.get(k));
  const scope=()=>params.set==='files'?'files':'groups';
  const tree=()=>params.view==='tree';
  const matrix=()=>scope()==='groups'&&params.view==='matrix';
  function poolParams(){
    const query=Object.fromEntries(['model','slot','set','view','q','shared','sort'].map(k=>[k,params[k]]));
    // Older numbered bookmarks without a collection still address Autoformer.
    if(!query.set&&/^#\d+$/.test(query.q))query.set='groups';
    return query;
  }
  function hash(page,more={}){
    const query=new URLSearchParams();
    for(const [k,v] of Object.entries({...poolParams(),...more}))if(v)query.set(k,String(v));
    return '#'+page+(query.size?'?'+query:'');
  }
  function entry(group,source,n,mode='assembled',site=''){
    const path=group?'mechanism/'+group.id:'sub/'+source+'/'+n;
    return hash(path,{from:source,sub:group?n:null,mode,site});
  }
  function href(url,label,attrs=''){
    return '<a href="'+esc(url)+'" '+attrs+'>'+label+'</a>';
  }
  const toggle=(key,id,txt,pressed)=>'<button data-'+key+'="'+id+'" aria-pressed="'+pressed+'"'+(key==='display'?' title="'+({table:'组件表',matrix:'模型矩阵',tree:'结构图'})[id]+'"':'')+'>'+txt+'</button>';
  const fileRoot=key=>base+'/blob/'+data.rev+'/tier2/'+key+'/code/';
  const fileLink=(key,row)=>fileRoot(key)+row.file+'#L'+row.lines.join('-L');
  function pool(){
    document.title='时序模型组件池 · TSCOMP';
    main.removeAttribute('tabindex');
    const file=scope()==='files';
    main.innerHTML=masthead(params.q,file?'搜索子组件、类名或文件':'搜索机制、模型、类名或文件')+'<section class="layout">'+sidebar()+'<section class="results">'+
      '<div class="catalog"><nav aria-label="组件类型">'+
      toggle('collection','groups',ic('cube')+'核心机制 <b>'+tier().groups.length+'</b>',!file)+
      toggle('collection','files',ic('code')+'子组件实现 <b>'+tier().rows.length+'</b>',file)+'</nav>'+
      '<div class="segments" role="group" aria-label="视图">'+
      toggle('display','table',ic('grid')+'<span>组件表</span>',!tree()&&!matrix())+
      (file?'':toggle('display','matrix',ic('matrix')+'<span>模型矩阵</span>',matrix()))+
      toggle('display','tree',ic('tree')+'<span>结构图</span>',tree())+'</div></div>'+
      '<div class="toolbar"><div class="meta"><div id="counts" role="status"></div>'+
      '<button class="plain" aria-expanded="false" aria-controls="rules" aria-label="合并说明" title="合并说明" data-rules>'+ic('info')+'</button></div>'+
      '<div class="filters">'+
      select('model',{'':'全部模型',...Object.fromEntries(models)},params.model,'模型')+
      '<label class="slotFilter">'+ic('filter')+select('slot',{'':'全部槽位',...slots},params.slot,'槽位')+'</label>'+
      (file?'':'<label class="shared"><input type="checkbox" aria-label="跨模型共享" id="shared" '+(params.shared?'checked':'')+'><span><span class="fullLabel">跨模型</span>共享</span></label>')+
      '<button class="plain" data-clear-tier aria-label="重置筛选" title="重置筛选">'+ic('reset')+'<span>重置</span></button></div>'+
      '</div>'+
      '<div id="rules" hidden><b>123 份实现怎样对应 43 个机制？</b>'+
      '<p>子组件指独立的实现文件，包括归一化、残差、裁剪等辅助计算。审计另列 92 条机制记录，按槽位和标准名归并。预处理、嵌入、编码、解码、后处理分别有 7、8、13、10、5 个核心机制。</p>'+
      '<p>例如，输入分解和编码层内分解都叫 <code>ma_decomp</code>，因槽位不同而分别保留。同一机制可对应多个模型或文件，跨模型互换性尚未验证。</p>'+
      '<p>非平稳 Transformer 的两条卷积嵌入与位置编码记录来自同一模型，合并后共有 91 个来源入口。每个刻度对应模型列表中的一个模型，橙色表示该论文涉及当前机制。点击模型名可查看论文、架构和代码。</p>'+
      link(base+'/blob/'+data.rev+'/tier2/pool.json','查看机制与来源映射')+'</div>'+
      '<div id="items"></div></section></section>';
    for(const el of $$('#q,.filters input,.filters select')){
      el.oninput=()=>{params[el.id]=el.type==='checkbox'?(el.checked?'1':''):el.value;poolFocus=null;results()};
    }
    results();
  }
  function queriedModel(){
    const q=(params.q||'').toLowerCase().trim();
    return [...models].find(([key,name])=>q===key||q===name.toLowerCase())?.[0];
  }
  function matches(row,file){
    const q=(params.q||'').toLowerCase().trim();
    if(!file&&params.shared&&row.origins.length<2)return false;
    if(!q)return true;
    const paper=queriedModel();
    if(paper)return file?row.model===paper:!!origin(row,paper);
    const records=file?[row]:row.origins.flatMap(o=>o.numbers.map(n=>implementation(o.model,n)));
    if(/^#\d+$/.test(q))return records.some(r=>r.number===Number(q.slice(1))&&(!params.model||r.model===params.model));
    const groups=file?bindings(row.model,row.number):[row];
    return [row.title,slots[row.slot],row.slot,...groups.flatMap(g=>[g.title,g.key]),
      ...records.flatMap(r=>[r.name,r.alias,r.file,r.model,models.get(r.model),r.title,number(r.number)])]
      .join(' ').toLowerCase().includes(q);
  }
  const findGroup=(file,k)=>bindings(k,file.number)[0];
  function chip(key,g,preferred=false){
    return href(entry(g,key),title(key),'class="modelChip'+(preferred?' preferred':'')+'" data-origin="'+key+'" title="查看 '+title(key)+' 的论文与实现"');
  }
  // One mark per model, in sidebar order. The number stays readable without color.
  function coverage(r){
    const names=r.origins.map(o=>models.get(o.model));
    return '<span class="coverage" title="'+esc(names.join('、'))+'"><span class="tracks" aria-hidden="true">'+
      [...models.keys()].map(k=>'<i'+(origin(r,k)?' class="on"':'')+'></i>').join('')+
      '</span><span>'+names.length+'<span class="sr"> 篇论文</span></span></span>';
  }
  function sortHeading(key,label){
    const dir=params.sort===key?'ascending':params.sort==='-'+key?'descending':'none';
    return '<th scope="col" aria-sort="'+dir+'"><button data-sort="'+key+'">'+label+ic(dir==='none'?'sort':dir)+'</button></th>';
  }
  function sorted(list,file){
    if(tree()||!params.sort)return list;
    const order=params.sort.startsWith('-')?-1:1;
    if(params.sort.endsWith('count')&&!file)return [...list].sort((a,b)=>order*(a.origins.length-b.origins.length));
    return [...list].sort((a,b)=>order*a.title.localeCompare(b.title,'zh-CN',{numeric:true}));
  }
  function tableRow(r,file){
    const preferred=params.model||queriedModel();
    const k=file?r.model:origin(r,preferred)?.model||r.origins[0].model;
    const g=file?findGroup(r,k):r;
    const id=file?r.model+'/'+r.number:r.id;
    const url=entry(g,k,file?r.number:null);
    const identifier=esc(file?r.name:r.key).replace(/([a-z0-9_])([A-Z])/g,'$1<wbr>$2');
    const primary=href(url,'<span class="role">'+(file?'<em>'+number(r.number)+'</em>':'')+esc(r.title)+'</span><code>'+identifier+'</code>','class="defLink"');
    const peers=file?bindings(k,r.number):[];
    const sources=file?'<div class="origins">'+href(url,title(k),'class="modelChip" data-origin="'+k+'"')+'</div>':
      '<div class="origins">'+r.origins.map(o=>chip(o.model,r,preferred===o.model)).join('')+'</div>';
    const count=file?(peers.length?peers.map(b=>href(entry(b,k,r.number),esc(b.title))).join(' '):'<small>独立实现</small>'):
      coverage(r);
    return '<tr data-row="'+id+'"><td>'+primary+'</td><td>'+badge(r.slot)+'</td><td>'+sources+'</td><td>'+count+'</td><td>'+ic('arrow')+'</td></tr>';
  }
  function modelTree(k,rows,file){
    const count=rows.length;
    if(!count)return '';
    let out='<details class="branch" data-group="'+k+'" '+(openGroups.has(k)||params.model||params.q?'open':'')+'><summary>'+ic('arrow')+ic(k)+title(k)+'<small>'+count+(file?' 个子组件':' 个机制')+'</small></summary>'+
      '<div class="levelhead"><b>第 1 层　模型槽位</b><b>第 2 层　'+(file?'拆解子组件':'核心机制')+'</b></div>';
    for(const slot of Object.keys(slots)){
      const items=rows.filter(r=>r.slot===slot);
      if(!items.length)continue;
      const children=items.map(r=>{
        const g=file?findGroup(r,k):r;
        const linkTo=entry(g,k,file?r.number:null);
        const shared=!file&&r.origins.length>1;
        const caption=file?number(r.number):shared?r.origins.length+' 篇':'';
        return href(linkTo,'<span>'+esc(r.title)+'</span>'+(caption?'<small>'+caption+'</small>':''),
          'class="leaf" data-origin="'+k+'" data-binding="'+(file?r.number:r.id)+'"');
      }).join('');
      out+='<div class="limb"><div class="parent"><button data-tier-slot="'+slot+'">'+badge(slot)+'<small>'+items.length+' 项</small></button></div><div class="children">'+children+'</div></div>';
    }
    return out+'</details>';
  }
  function modelMatrix(hits,selected){
    const keys=[...models.keys()];
    const columns=keys.map(k=>'<col data-column="'+k+'">').join('');
    const headers=keys.map(k=>{
      const name=title(k).replace(' ','<br>');
      return '<th scope="col"><button data-axis="'+k+'" title="筛选 '+title(k)+'" aria-pressed="'+(params.model===k)+'">'+
        '<span>'+name+'</span>'+ic(k)+'</button></th>';
    }).join('');
    const rows=hits.map(g=>{
      const first=origin(g,selected)||g.origins[0];
      const label=href(entry(g,first.model),'<span class="tag '+g.slot+'" title="'+slots[g.slot]+'">'+slots[g.slot]+'</span>'+
        '<span>'+esc(g.title)+'</span>','class="matrixName"');
      const cells=keys.map(k=>{
        const o=origin(g,k);
        const hint=title(k)+' · '+esc(g.title)+(o?' · '+o.numbers.length+' 个关联实现':' · 无关联记录');
        const cell=o?href(entry(g,k),'','data-origin="'+k+'" aria-label="'+hint+'"'):'<i aria-hidden="true"></i>';
        return '<td data-cell="'+k+'" title="'+hint+'">'+cell+'</td>';
      }).join('');
      return '<tr><th scope="row">'+label+'</th>'+cells+'</tr>';
    }).join('');
    return '<div class="matrixScroll" role="region" aria-label="机制与来源模型对照" tabindex="0">'+
      '<table class="matrixTable"><colgroup><col>'+columns+'</colgroup><thead><tr>'+
      '<th scope="col"><b>机制与模型</b><span>点击色块查看实现</span></th>'+headers+
      '</tr></thead><tbody>'+rows+'</tbody></table></div>';
  }
  function linkColumn(table,cell){
    const key=cell?.dataset.cell;
    for(const node of table.querySelectorAll('[data-column],[data-axis]')){
      node.classList.toggle('linked',!!key&&(node.dataset.column||node.dataset.axis)===key);
    }
  }
  function setupMatrix(items){
    const table=items.querySelector('.matrixTable');
    table.onpointerover=ev=>linkColumn(table,ev.target.closest('[data-cell]'));
    table.onpointerleave=()=>linkColumn(table,table.querySelector(':focus')?.closest('[data-cell]'));
    table.onfocusin=ev=>linkColumn(table,ev.target.closest('[data-cell]'));
    table.onfocusout=()=>linkColumn(table,null);
    table.onkeydown=ev=>{
      const cell=ev.target.closest('[data-cell]');
      if(!cell||ev.ctrlKey||ev.altKey||ev.metaKey||ev.shiftKey)return;
      const offsets={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]};
      if(!Object.hasOwn(offsets,ev.key))return;
      ev.preventDefault();
      const [dy,dx]=offsets[ev.key];
      let y=cell.parentElement.rowIndex,x=cell.cellIndex;
      for(;;){
        y+=dy;
        x+=dx;
        const next=table.rows[y]?.cells[x];
        if(!next||!next.dataset.cell)return;
        const target=next.querySelector('a');
        if(target){
          target.focus({preventScroll:true});
          target.scrollIntoView({block:'nearest',inline:'nearest'});
          return;
        }
      }
    };
  }
  function results(){
    const file=scope()==='files', all=file?tier().rows:tier().groups;
    const matched=all.filter(r=>matches(r,file));
    const list=matched.filter(r=>!params.slot||params.slot===r.slot);
    const forModel=(k,rows=list)=>!k?rows:rows.filter(r=>file?r.model===k:origin(r,k));
    const selectedModel=params.model||queriedModel();
    const hits=forModel(selectedModel);
    updateLandscape(forModel(selectedModel,matched),params.slot);
    replace(hash('pool'));
    $('#models').innerHTML=modelList('paper-filter',params.model,k=>forModel(k).length);
    $('#model').value=params.model||'';
    $('#slot').value=params.slot||'';
    const modelCount=[...models.keys()].filter(k=>forModel(k,hits).length&&(!selectedModel||selectedModel===k)).length;
    const total='<b id="total">'+hits.length+'</b>';
    $('#counts').innerHTML=(file?'共 '+total+' 个子组件':'共 '+total+' 个机制')+
      '<span class="modelCount"><i></i>'+modelCount+' 个模型</span>'+(file?'':'<i></i>'+hits.filter(r=>r.origins.length>1).length+' 个跨模型共享');
    const items=$('#items');
    if(!hits.length){
      items.innerHTML='<div class="empty">'+ic('search')+'<strong>未找到匹配的组件</strong><p>试试模型名、机制名或更短的关键词。</p><button data-clear-tier>清除筛选</button></div>';return;
    }
    if(matrix()){
      items.innerHTML=modelMatrix(sorted(hits,file),selectedModel);
      setupMatrix(items);
    }else if(tree()){
      const keys=selectedModel?[selectedModel]:[...models.keys()];
      items.innerHTML='<div class="treehead">'+(file?'编号对应各模型的子组件文件，按所属槽位归类。':'每个模型单独展开。共享机制在所属模型下分别显示，点击进入该模型的架构。')+'</div>'+
        keys.map(k=>modelTree(k,forModel(k,hits),file)).join('');
      for(const node of $$('.branch'))node.ontoggle=()=>{if(node.isConnected)node.open?openGroups.add(node.dataset.group):openGroups.delete(node.dataset.group)};
    }else{
      items.innerHTML='<table class="tierTable '+(file?'fileTable':'mechanismTable')+'"><thead><tr>'+
        sortHeading('name',file?'子组件名称':'机制名称')+'<th scope="col">所属槽位</th>'+
        '<th scope="col">来源模型</th>'+(file?'<th scope="col">关联机制</th>':sortHeading('count','来源数'))+
        '<th aria-label="详情"></th></tr></thead><tbody>'+
        sorted(hits,file).map(r=>tableRow(r,file)).join('')+'</tbody></table>';
    }
  }

  function resolve(path){
    let model=params.from, n=Number(params.sub), group;
    if(path.startsWith('sub/')){
      const [,key,index]=path.split('/');
      model=key;n=Number(index);
      if(!implementation(key,n))return null;
      group=bindings(key,n)[0];
    }else{
      group=tier().groups.find(g=>'mechanism/'+g.id===path);
      if(!group)return null;
      if(!origin(group,model))model=origin(group,params.model)?.model||group.origins[0].model;
    }
    const sources=group?.origins||[{model,numbers:[n],count:1}];
    const numbers=sources.find(o=>o.model===model).numbers;
    if(!numbers.includes(n))n=numbers[0];
    return {group,model,n,sources,numbers,mode:params.mode==='native'?'native':'assembled'};
  }
  function sourceTabs(a){
    const {group,model,sources,mode}=a;
    return '<div class="sourceTabs"><b>来源模型 <small>'+sources.length+' 篇</small></b><nav aria-label="选择来源论文">'+
      sources.map(s=>href(entry(group,s.model,s.model===model?a.n:s.numbers[0],mode),
        title(s.model)+(s.model===model?ic('check'):''),
        'data-source="'+s.model+'" aria-current="'+(s.model===model?'true':'false')+'"')).join('')+'</nav></div>';
  }
  function paperPlate(a){
    const {old,model,row}=a,p=old.paper;
    const printed=row.native.regions;
    const hint=printed.length?'蓝框标出对应的论文区域，部分区域包含相邻运算。':
      model==='dlinear'?'图 2 只展示基础 Linear。双分支实现见下方架构对比。':'论文图中未单独标出此操作，可在下方查看代码位置。';
    return '<section id="source"><div class="sectionhead"><h2>组件来源</h2>'+link(p.url+'#page='+p.page,'论文原文')+
      link(p.project,'作者项目')+'</div><p class="paper-title">'+esc(p.title)+'</p>'+
      '<div class="paperbox"><div class="plateTitle"><b>'+title(model)+' · '+(model==='crossformer'?'作者原图':'论文原图')+'</b><span>'+
      esc(p.ref)+' · 第 '+p.page+' 页</span>'+zoomBtn('paper')+'</div><div class="sourceGrid">'+
      '<div id="paper" class="plot">'+inline(old.svg[p.map],'paper')+'</div><div class="insight"><h3>架构创新</h3><p>'+
      esc(p.insight).replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>')+'</p><div id="paperCaption"><span>'+hint+'</span></div></div></div></div></section>';
  }
  function implementationRow(a){
    const {group,model,numbers,n,row,pack,mode}=a;
    const bound=bindings(model,n);
    const record=group&&pack.records[group.id];
    let html='<div class="choice"><div><b>当前实现</b>'+badge(row.slot)+
      '<span>'+title(model)+'</span></div><div class="pick">';
    for(const index of numbers){
      const other=implementation(model,index);
      html+=href(entry(group,model,index,mode),'<em>'+number(index)+'</em>'+esc(other.title),
        'data-local="'+index+'" aria-current="'+(n===index)+'"');
    }
    html+='</div><code>'+esc(row.name)+'</code>'+link(fileLink(model,row),ic('code')+'查看源码','fileLink')+'</div>';
    if(bound.length>1)html+='<div class="crosslinks"><b>同一实现涉及</b>'+
      bound.map(g=>href(entry(g,model,n,mode),esc(g.title),'aria-current="'+(g===group)+'"')).join('')+'</div>';
    if(record?.note)html+='<p class="bindingNote">'+esc(record.note)+'</p>';
    if(!record)html+='<p class="bindingNote">此文件未单独归入核心机制池，保留在来源模型的完整装配中。</p>';
    return html;
  }
  function architecture(a){
    const {row,model,nativeSites}=a;
    return '<section id="architecture"><div class="sectionhead"><h2>架构对比</h2><div class="segments">'+
      toggle('lens','native','原版模式',a.mode==='native')+toggle('lens','assembled','拆解模式',a.mode==='assembled')+'</div></div>'+
      '<div class="comparator"><div id="selectors">'+badge(row.slot)+'<strong>'+title(model)+' / '+number(row.number)+' '+esc(row.title)+'</strong>'+
      '<div id="positions">'+(nativeSites.length>1?nativeSites.map(s=>toggle('position',s.id,esc(s.label),a.site===s)).join(''):'')+'</div>'+
      '<span class="read">nn_viz　↑ 自下向上读图</span></div>'+
      '<div class="plates"><div class="overview"><div class="plateTitle"><b id="modelHeading"></b>'+zoomBtn('model','放大整图')+'</div><div id="model" class="plot"></div></div>'+
      '<div class="detail"><div class="plateTitle"><b id="focusHeading"></b>'+zoomBtn('focus','放大局部')+'</div>'+
      '<div class="focusStage"><div class="spaceAbove"></div><div class="focusBody"><div id="focus" class="plot"></div></div><div class="spaceBelow"></div></div></div></div>'+
      '<div class="loc"><div id="ref"></div><div id="path"></div></div></div>'+
      (row.native.note?'<p class="note">'+esc(row.native.note)+'</p>':'')+'</section>';
  }
  function receipt(a){
    const {pack,group,model,row}=a;
    const info=group&&pack.records[group.id], l2=pack.l2;
    const papers=info?'<details class="metaDetails"><summary>来源记录与归并依据 · '+info.records.length+' 条</summary>'+
      '<p>机制按审计表中的槽位和标准名分组。对应文件由人工核对，组内实现可能有不同的接口或计算范围。</p>'+
      info.records.map(x=>'<h3>'+esc(x.name)+'</h3><p>'+esc(x.description)+'</p><p><code>'+esc(x.source_location)+'</code></p>').join('')+
      '<p>实现登记名　<code>'+esc(row.alias)+'</code>　审计机制　<code>'+esc(group.id)+'</code></p>'+
      link(base+'/blob/'+data.rev+'/tier2/pool.json','查看来源清单')+'</details>':'';
    return '<section id="checks"><h2>验证记录</h2><div class="record"><div><b>'+title(model)+' · 二级细拆</b>'+
      '<span class="status pass">子组件独立重放通过</span><span class="status pass">整模回装通过</span></div>'+
      '<p>整模输出 <code>['+l2.out_shape.join(', ')+']</code>，与原模型最大绝对差 <code>'+metric(l2.max_abs)+'</code>。'+
      '结果取自交付包最终记录。独立检查重放装配时捕获的输入，跨模型互换性尚未验证。</p>'+
      link(base+'/blob/'+data.rev+'/tier2/'+model+'/manifest.json','查看验证记录')+'</div></section>'+papers;
  }
  function mark(panel,ids,related=[]){
    for(const el of $$('#'+panel+' [data-node-id]')){
      el.classList.toggle('chosen',ids.includes(el.dataset.nodeId));
      el.classList.toggle('related',!ids.includes(el.dataset.nodeId)&&related.includes(el.dataset.nodeId));
    }
  }
  function paintTier(){
    const a=active,{row,model,group,n,pack,old,site}=a,ref=row.native,orig=a.mode==='native';
    const lens=site.native, plot=$('#model'), detail=$('#focus');
    const local=orig?old.svg[lens.detail]:pack.svg[n];
    $$('[data-lens]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.lens===a.mode));
    $$('[data-position]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.position===site.id));
    $('#positions').hidden=!orig;
    $('#modelHeading').textContent=models.get(model)+(orig?' · 原模型':' · 子组件装配');
    $('#focusHeading').textContent=orig?site.label+' · 原版计算上下文':number(n)+' '+row.title+' · 子组件';
    plot.innerHTML=inline(orig?old.svg[old.graphs.forecast.native]:pack.svg.assembled,'model');
    detail.innerHTML=inline(local,'focus');
    const ids=orig?(a.nativeSites.length>1?ref.nodes.filter(id=>lens.nodes.includes(id)):ref.nodes):row.nodes;
    mark('model',ids,orig?ref.nodes:a.numbers.flatMap(i=>pack.rows[i-1].nodes));
    if(orig)for(const step of ref.steps)$('#focus [data-step="'+step+'"]')?.classList.add('landmark');
    const svg=plot.querySelector('svg'), bounds=svg.viewBox.baseVal;
    svg.style.maxWidth=Math.min(bounds.width*1.18,Math.max(655,bounds.height*.82)*bounds.width/bounds.height)+'px';
    const boxes=$$('#model .chosen').map(e=>e.getBBox());
    const center=(Math.min(...boxes.map(b=>b.y))+Math.max(...boxes.map(b=>b.y+b.height)))/2;
    const bias=Math.min(.94,Math.max(.06,(center/bounds.height-.2)/.6));
    $('.spaceAbove').style.flexGrow=bias;$('.spaceBelow').style.flexGrow=1-bias;
    $('#ref').innerHTML=orig?'<b>原版来源</b>　<code>'+esc(lens.source)+'</code>':
      link(fileLink(model,row),esc(row.file))+link(fileRoot(model)+'assembled_model.py','整模装配代码');
    $('#path').textContent=(orig?(ref.steps.length?'蓝色下划线标出相关原版步骤。':'原版图标记交接位置。'):
      (a.numbers.length>1?'实线框为当前文件，虚线框为同一机制的其他关联实现。':'蓝框标出当前文件在装配中的位置。'))+
      '波形与网格为示意。';
    const url=entry(group,model,n,a.mode,a.nativeSites.length>1?site.id:'');
    replace(url);
    for(const el of $$('[data-source],[data-local],.crosslinks a')){
      const u=new URL(el.href);
      const [page,q]=u.hash.split('?'), opts=new URLSearchParams(q);
      opts.set('mode',a.mode);el.setAttribute('href',page+'?'+opts);
    }
    main.dataset.ready=group?'mechanism/'+group.id:'sub/'+model+'/'+n;
    main.dataset.origin=model;main.dataset.number=n;
  }
  function show(a){
    const {group,model,n,row,old}=a;
    const subject=group?.title||row.title;
    document.title=subject+' · '+models.get(model)+' · TSCOMP';
    main.innerHTML='<article>'+readingNav()+'<div class="actions">'+
      href(hash('pool',{model,view:'tree',set:'files',q:'',slot:'',shared:''}),ic('tree')+'<span>本模型结构图</span>','class="modelTreeLink" title="本模型结构图"')+
      '<button data-share title="复制链接">'+ic('link')+'<span>复制链接</span></button></div></div>'+
      '<div class="heading"><div><h1>'+esc(subject)+'</h1><code>'+esc(group?.key||row.alias)+'</code></div></div>'+
      sourceTabs(a)+implementationRow(a)+paperPlate(a)+architecture(a)+receipt(a)+
      '<div class="end"><button data-return-tier>'+ic('back')+'返回组件池</button><a href="#pool">全部机制</a></div></article>';
    const svg=$('#paper svg');
    const bitmap=document.createElementNS(svg.namespaceURI,'image');
    bitmap.setAttribute('href',old.paper.image);bitmap.setAttribute('width','100%');bitmap.setAttribute('height','100%');
    svg.querySelector('title').after(bitmap);
    mark('paper',row.native.regions);
    paintTier();
  }
  function returnToPool(){
    if(history.state?.from==='tier')history.back();
    else {replace(hash('pool'));route()}
  }
  async function draw(path,options,token){
    const wasDetail=!!active;
    active=null;params=options;main.className='tier';
    for(const k of ['origin','number'])delete main.dataset[k];
    if(!['name','-name','count','-count'].includes(params.sort)||(scope()==='files'&&params.sort?.endsWith('count')))delete params.sort;
    if(!matrix()&&!tree())delete params.view;
    if(params.model&&!models.has(params.model))delete params.model;
    if(params.slot&&!Object.hasOwn(slots,params.slot))delete params.slot;
    if(!path||path==='pool'){
      pool();
      if(wasDetail&&poolFocus&&location.hash===poolReturn){
        const selected=$$('#items a').find(el=>el.getAttribute('href')===poolFocus.url&&el.dataset.origin===poolFocus.source);
        $('.matrixScroll')?.scrollTo(poolFocus.x||0,poolFocus.y||0);
        selected?.focus({preventScroll:true});
        scrollTo(0,poolScroll);
      }else scrollTo(0,0);
      return;
    }
    const a=resolve(path);
    if(!a){main.innerHTML='<div class="empty">找不到这个组件。<a href="#pool">返回组件池</a></div>';return}
    const {model,n}=a;
    const oldY=scrollY;
    if(!wasDetail){scrollTo(0,0);main.innerHTML='<div class="empty" role="status">正在打开 '+title(model)+'…</div>'}
    try{
      const [old,pack]=await Promise.all([loadPack('coarse-'+model),loadPack('tier2-'+model)]);
      if(token!==epoch)return;
      const row=pack.rows[n-1];
      const nativeSites=old.definitions.find(d=>d.slots[0]===row.native.slot).sites.filter(s=>row.native.sites.includes(s.id));
      active=Object.assign(a,{old,pack,row,nativeSites,site:nativeSites.find(s=>s.id===params.site)||nativeSites[0]});
      show(active);
      if(wasDetail)scrollTo(0,oldY);
      syncReadingNav();
    }catch(error){
      if(token!==epoch)return;
      console.error(error);
      main.innerHTML='<div class="empty">无法加载 '+title(model)+' 的组件资源。<button data-retry>重试</button><a href="#pool">返回组件池</a></div>';
    }
  }
  document.addEventListener('click',ev=>{
    if(!document.querySelector('main.tier'))return;
    const el=ev.target.closest('button,a,tr');
    if(!el)return;
    const d=el.dataset;
    if(el.matches('tr[data-row]')){el.querySelector('.defLink').click();return}
    if(el.matches('#items a,[data-source],[data-local],.crosslinks a')){
      if(ev.metaKey||ev.ctrlKey||ev.shiftKey||ev.altKey||ev.button)return;
      ev.preventDefault();
      const url=el.getAttribute('href');
      if(el.matches('#items a')){
        const frame=$('.matrixScroll');
        poolScroll=scrollY;poolReturn=location.hash;
        poolFocus={url,source:d.origin,x:frame?.scrollLeft,y:frame?.scrollTop};
        go(url,'tier');
      }else if(url!==location.hash){replace(url);route()}
      return;
    }
    if('returnTier' in d){returnToPool();return}
    if(active){
      if(d.lens){active.mode=d.lens;paintTier()}
      if(d.position){active.site=active.nativeSites.find(s=>s.id===d.position);paintTier()}
      return;
    }
    if('rules' in d){
      const box=$('#rules');box.hidden=!box.hidden;el.setAttribute('aria-expanded',!box.hidden);return;
    }
    if(d.sort){
      const first=d.sort==='count'?'-count':'name',second=d.sort==='count'?'count':'-name';
      params.sort=params.sort===first?second:params.sort===second?'':first;
      results();
      const sortedTable=$('#items');
      if(sortedTable.getBoundingClientRect().top<0)sortedTable.scrollIntoView();
      $('#items [data-sort="'+d.sort+'"]').focus({preventScroll:true});
      return;
    }
    if(d.peak){
      params.slot=d.peak===params.slot?'':d.peak;
      poolFocus=null;
      results();
      return;
    }
    if(d.axis){
      params.model=d.axis===params.model?'':d.axis;
      const scroll=$('.matrixScroll').scrollLeft;
      poolFocus=null;
      results();
      if($('.matrixScroll')){
        $('.matrixScroll').scrollLeft=scroll;
        $('[data-axis="'+d.axis+'"]').focus({preventScroll:true});
        if($('#items').getBoundingClientRect().top<0)$('#items').scrollIntoView();
      }
      return;
    }
    if('paperFilter' in d)params.model=d.paperFilter;
    else if(d.collection){
      if(d.collection===scope())return;
      if(matrix())delete params.view;
      params.set=d.collection==='files'?'files':'';
      delete params.shared;
      if(params.sort?.endsWith('count'))delete params.sort;
    }
    else if(d.display)params.view=d.display==='table'?'':d.display;
    else if(d.tierSlot)params.slot=d.tierSlot===params.slot?'':d.tierSlot;
    else if('clearTier' in d)params={set:params.set,view:params.view};
    else return;
    poolFocus=null;
    const selector='paperFilter' in d?'[data-paper-filter][aria-pressed=true]':
      d.display?'[data-display][aria-pressed=true]':d.collection?'[data-collection][aria-pressed=true]':
      d.tierSlot?'#slot':'[data-clear-tier]';
    if(d.collection||d.display||'clearTier' in d)pool();
    else results();
    $(selector).focus({preventScroll:true});
    // A model can be changed from the sticky rail far down a long result list.
    if($('.catalog').getBoundingClientRect().top<0)$('.catalog').scrollIntoView();
  });
  function keyboard(ev){
    if(ev.key==='Escape'&&active)returnToPool();
    if(ev.key==='/'&&!active&&!ev.ctrlKey&&!ev.metaKey&&document.activeElement.tagName!=='INPUT'){
      ev.preventDefault();$('#q')?.focus();
    }
  }
  return {route:draw,keyboard};
})();
