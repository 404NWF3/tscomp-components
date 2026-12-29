'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const read = file=>JSON.parse(fs.readFileSync(path.join(__dirname,'..',file),'utf8'));

async function checkCatalogControls(page,mechanisms){
  const table=page.locator('.tierTable');
  assert.equal(await page.getAttribute('#primary [aria-current]','href'),'#pool');
  await page.keyboard.press('/');
  assert(await page.locator('#q').evaluate(el=>el===document.activeElement));
  await page.fill('#q','no_matching_component');
  await page.click('#items [data-clear-tier]');
  await page.click('[data-rules]');
  assert(await page.isVisible('#rules'));
  await page.click('[data-rules]');

  const models=await page.locator('#models [data-paper-filter]').evaluateAll(nodes=>
    nodes.map(el=>el.dataset.paperFilter).filter(Boolean));
  const rows=()=>table.locator('tbody tr').evaluateAll(nodes=>nodes.map(el=>({
    id:el.dataset.row,
    tracks:[...el.querySelectorAll('.tracks i')].map(i=>i.classList.contains('on'))
  })));
  const initial=await rows();
  assert.deepEqual(initial,mechanisms.map(g=>({
    id:g.id,tracks:models.map(model=>g.origins.some(o=>o.model===model))
  })));
  const byCount=(a,b)=>a.tracks.filter(Boolean).length-b.tracks.filter(Boolean).length;
  const countOrder=page.locator('[data-sort=count]');
  await countOrder.press('Enter');
  const descending=[...initial].sort((a,b)=>byCount(b,a));
  assert.deepEqual(await rows(),descending);
  assert.equal(await table.locator('[aria-sort=descending] button').getAttribute('data-sort'),'count');
  await page.click('#theme');
  await page.reload();
  await table.waitFor();
  assert.equal(await page.getAttribute('html','data-theme'),'dark');
  assert.deepEqual(await rows(),descending);
  await page.click('#theme');
  await page.locator('.defLink').first().click();
  await page.waitForSelector('main[data-ready]');
  await page.click('[data-return-tier]');
  await table.waitFor();
  assert.deepEqual(await rows(),descending);
  await countOrder.click();
  assert.deepEqual(await rows(),[...initial].sort(byCount));
  await countOrder.click();
  assert.deepEqual(await rows(),initial);
  await page.click('[data-sort=name]');
  assert.equal(await table.locator('[aria-sort=ascending] button').getAttribute('data-sort'),'name');
  await page.click('[data-clear-tier]');
  await page.evaluate(()=>scrollTo(0,1000));
  await page.click('#toTop');
  assert.equal(await page.evaluate(()=>scrollY),0);
  for(const width of [320,390,768,1024]){
    await page.setViewportSize({width,height:820});
    for(const set of ['files','groups']){
      await page.click('[data-collection='+set+']');
      assert.equal(await page.locator('tr[data-row]').count(),set==='files'?123:43);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),
        'Overflow in '+set+' at '+width);
    }
  }
  await page.selectOption('#slot','encoder');
  assert.equal(await table.locator('tbody tr').count(),13);
  await page.click('[data-clear-tier]');
  await page.setViewportSize({width:1440,height:950});
}

// The ridges are an illustration. Check their underlying counts against
// the actual manifest, as well as every selectable cell in the matrix.
async function checkExploration(page,mechanisms){
  const peaks=()=>page.locator('[data-peak] b').evaluateAll(nodes=>nodes.map(n=>Number(n.textContent)));
  assert.deepEqual(await peaks(),[7,8,13,10,5]);
  await page.click('[data-peak=encoder]');
  assert.equal(await page.inputValue('#slot'),'encoder');
  assert.equal(await page.locator('tr[data-row]').count(),13);
  await page.click('[data-peak=encoder]');
  await page.click('[data-collection=files]');
  assert.deepEqual(await peaks(),[15,33,32,25,18]);
  assert.equal(await page.locator('[data-display=matrix]').count(),0);
  await page.click('[data-collection=groups]');
  await page.click('[data-display=matrix]');
  await page.reload();
  await page.waitForSelector('.matrixTable');
  const cells=await page.locator('.matrixTable [data-cell] a').evaluateAll(nodes=>
    nodes.map(node=>{
      const [id,query]=new URL(node.href).hash.split('?');
      return [id,node.closest('[data-cell]').dataset.cell,new URLSearchParams(query).get('from')];
    }));
  assert.deepEqual(cells.sort(),mechanisms.flatMap(g=>
    g.origins.map(o=>['#mechanism/'+g.id,o.model,o.model])).sort());
  await page.click('[data-axis=autoformer]');
  assert.deepEqual(await peaks(),[1,2,1,3,2]);
  assert.equal(await page.locator('.matrixTable tbody tr').count(),9);
  await page.click('[data-axis=autoformer]');
  await page.check('#shared');
  assert.deepEqual(await peaks(),[3,5,3,3,3]);
  await page.uncheck('#shared');
  const projection='.matrixTable a[href*="/linear_time?"]';
  const dlinear=page.locator(projection+'[data-origin=dlinear]');
  await dlinear.press('ArrowRight');
  assert.equal(await page.evaluate(()=>document.activeElement.dataset.origin),'itransformer');
  await page.setViewportSize({width:390,height:844});
  const scroller=page.locator('.matrixScroll');
  assert(await scroller.evaluate(el=>{
    el.scrollIntoView({block:'center'});
    el.scrollTo(210,610);
    const box=el.getBoundingClientRect();
    const topLeft=document.elementFromPoint(box.left+18,box.top+55);
    return topLeft.closest('th')===el.querySelector('thead th');
  }),'The pinned header should stay above the scrolling row labels');
  const patch=page.locator(projection+'[data-origin=patchtst]');
  await patch.click();
  await page.waitForSelector('main[data-ready][data-origin=patchtst]');
  await page.emulateMedia({reducedMotion:'reduce'});
  for(const section of ['architecture','checks','source']){
    await page.click('[data-section='+section+']');
    await page.waitForSelector('button[data-section='+section+'][aria-current]');
    assert(await page.locator('#'+section+' h2').evaluate(heading=>{
      const y=heading.getBoundingClientRect().top;
      return y>=document.querySelector('.detailNav').getBoundingClientRect().bottom-1&&y<innerHeight;
    }));
  }
  await page.click('[data-zoom=paper]');
  const sheet=page.locator('#sheet');
  const box=await sheet.boundingBox();
  const x=box.x+box.width/2,y=box.y+box.height/2;
  await page.mouse.dblclick(x,y);
  assert.equal(await page.textContent('#zoomPercent'),'240%');
  const left=await sheet.evaluate(el=>el.scrollLeft);
  await page.mouse.move(x,y);
  await page.mouse.down();
  await page.mouse.move(x-60,y,{steps:4});
  await page.mouse.up();
  assert((await sheet.evaluate(el=>el.scrollLeft))>left+40);
  await page.keyboard.press('0');
  assert.equal(await page.textContent('#zoomPercent'),'100%');
  await page.click('[data-dismiss]');
  await page.click('[data-return-tier]');
  await page.waitForSelector('.matrixScroll');
  assert(await page.locator('.matrixScroll').evaluate(el=>el.scrollLeft>0));
  assert(await patch.evaluate(el=>el===document.activeElement));
  await page.emulateMedia({reducedMotion:'no-preference'});
  await page.setViewportSize({width:1440,height:950});
  await page.click('[data-display=table]');
  await page.locator('[data-row="embedding_tokenization/linear_time"] [data-origin=patchtst]').click();
  await page.waitForSelector('main[data-ready][data-origin=patchtst]');
  await page.locator('#architecture').evaluate(el=>el.scrollIntoView());
  assert(await page.locator('#focus svg').evaluate(el=>{
    const box=el.getBoundingClientRect();
    return box.top>=0&&box.bottom<=innerHeight;
  }),'Local graph should be visible beside the assembly');
  await page.click('[data-return-tier]');
  await page.waitForSelector('.tierTable');
  console.log('Checked slot totals, 91 matrix links, keyboard navigation, narrow screens, section jumps and image panning.');
}

// Run the same interaction checks against the local build and the Pages origin.
module.exports=async function testTier(page,base,index){
  const {mechanisms}=read('tier2/pool.json');
  await page.goto(base+'#pool');
  await page.waitForSelector('.tierTable');
  assert.equal(await page.locator('tr[data-row]').count(),43);
  assert.equal(await page.locator('tr [data-origin]').count(),91);
  await checkCatalogControls(page,mechanisms);
  await checkExploration(page,mechanisms);
  await page.check('#shared');
  assert.equal(await page.locator('tr[data-row]').count(),17);
  await page.uncheck('#shared');
  const link='[data-row="embedding_tokenization/linear_time"]';
  await page.locator(link+' [data-origin=patchtst]').click();
  const ready=async(key,n)=>page.locator('main[data-origin="'+key+'"][data-number="'+n+'"]').waitFor();
  await ready('patchtst',1);
  await page.click('[data-lens=native]');
  await page.click('[data-source=dlinear]');
  await ready('dlinear',1);
  assert.equal(await page.getAttribute('[data-lens][aria-pressed=true]','data-lens'),'native');
  const share=page.url();
  await page.reload();await ready('dlinear',1);
  assert.equal(page.url(),share);
  await page.click('[data-return-tier]');
  await page.click('[data-paper-filter=patchtst]');
  await page.click(link+' .defLink');await ready('patchtst',1);
  await page.click('[data-return-tier]');
  await page.waitForSelector('.tierTable');
  assert.equal(await page.inputValue('#model'),'patchtst');
  await page.click('[data-clear-tier]');
  await page.fill('#q','PatchTST');
  await page.click(link+' .defLink');await ready('patchtst',1);
  await page.click('[data-source=dlinear]');await ready('dlinear',1);
  await page.click('.modelTreeLink');
  await page.waitForSelector('[data-group=dlinear] .leaf');
  assert.equal(await page.locator('.branch').count(),1);
  assert.equal(await page.locator('.branch .leaf').count(),6);
  await page.fill('#q','#05');
  await page.reload();
  await page.waitForSelector('.leaf[data-origin=dlinear][data-binding="5"]');
  assert.equal(await page.locator('.branch .leaf').count(),1);
  await page.goto(base+'#pool');
  await page.waitForSelector('.tierTable');
  await page.click('[data-display=tree]');
  const links=await page.locator('.branch .leaf').evaluateAll(ns=>ns.map(n=>[n.dataset.binding,n.dataset.origin,n.href]));
  assert.equal(links.length,91);
  const seen=new Set();
  for(const [id,model,href] of links){
    const uri=new URL(href).hash, query=new URLSearchParams(uri.split('?')[1]);
    assert.equal(uri.split('?')[0],'#mechanism/'+id);
    assert.equal(query.get('from'),model);
    assert(mechanisms.find(g=>g.id===id).origins.some(o=>o.model===model));
    seen.add(id+'@'+model);
  }
  assert.equal(seen.size,91);
  const leaf='[data-group=dlinear] .leaf[data-binding="embedding_tokenization/linear_time"]';
  await page.locator('[data-group=dlinear]').evaluate(el=>el.open=true);
  await page.click(leaf);await ready('dlinear',1);
  await page.click('[data-return-tier]');
  await page.click('[data-collection=files]');
  const files=await page.locator('.branch .leaf').evaluateAll(ns=>ns.map(n=>[n.dataset.origin,Number(n.dataset.binding),n.href]));
  assert.equal(files.length,123);
  assert.equal(new Set(files.map(([m,n])=>m+'/'+n)).size,123);

  const manifests={},references={};
  for(const m of new Set(files.map(f=>f[0]))){
    manifests[m]=read('tier2/'+m+'/manifest.json').rows;
    const old=read('components/coarse/'+m+'/manifest.json');
    references[m]={title:old.paper.title,png:old.paper.image_digest.slice(0,16),
      sites:Object.fromEntries(old.definitions.map(r=>[r.slots[0],r.sites.map(s=>({id:s.id,steps:s.native.steps}))]))};
  }
  // Follow the actual links and inspect what the DOM chose, independently
  // of the app's own resolution functions or its in-memory model cache.
  const results=await page.evaluate(async ({files,manifests,references,mechanisms})=>{
    const one=s=>document.querySelector(s), many=s=>[...document.querySelectorAll(s)];
    const same=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error(location.hash+' '+JSON.stringify(a)+' != '+JSON.stringify(b))};
    const wait=async(m,n)=>{
      for(let i=0;i<600;i++){
        if(one('main[data-origin="'+m+'"][data-number="'+n+'"]'))return;
        await new Promise(r=>setTimeout(r,20));
      }
      throw Error('missing rendered detail '+location.hash);
    };
    const picked=id=>many('#'+id+' .chosen').map(x=>x.dataset.nodeId).sort();
    const steps=()=>many('#focus [data-step]').map(el=>el.textContent);
    const check=(m,n)=>{
      const r=manifests[m][n-1],paper=references[m];
      same(one('.paper-title').textContent,paper.title);
      same(one('#paper image').getAttribute('href').includes(paper.png),true);
      same(one('[data-source][aria-current=true]').dataset.source,m);
      same(one('.choice code').textContent,r.name);
      same(one('.fileLink').href.includes('/tier2/'+m+'/code/'+r.file+'#'),true);
      same(picked('paper'),r.native.regions.slice().sort());
      one('[data-lens=assembled]').click();
      same(picked('model'),r.nodes.slice().sort());
      same(steps(),r.steps);
      same(one('#ref a').href.includes('/tier2/'+m+'/code/'+r.file+'#'),true);
      one('[data-lens=native]').click();
      for(const site of r.native.sites){
        if(r.native.sites.length>1)one('[data-position="'+site+'"]').click();
        const lens=paper.sites[r.native.slot].find(s=>s.id===site);
        same(steps(),lens.steps);
        same(many('#focus .landmark').map(e=>Number(e.dataset.step)),r.native.steps);
        const chosen=picked('model');
        same(chosen.length>0&&chosen.every(id=>r.native.nodes.includes(id)),true);
      }
      same(document.documentElement.scrollWidth<=innerWidth+1,true);
    };
    let choices=0,origins=0;
    for(const [m,n,url] of files){
      location.hash=new URL(url).hash;
      await wait(m,n);check(m,n);
    }
    for(const g of mechanisms){
      const first=g.origins[0];
      location.hash='#mechanism/'+g.id+'?from='+first.model+'&sub='+first.numbers[0];
      for(let i=0;i<500&&!one('main[data-ready="mechanism/'+g.id+'"][data-origin="'+first.model+'"]');i++)
        await new Promise(r=>setTimeout(r,15));
      same(many('[data-source]').map(el=>el.dataset.source),g.origins.map(o=>o.model));
      for(const o of g.origins){
        one('[data-source="'+o.model+'"]').click();
        await wait(o.model,o.numbers[0]);
        origins++;
        same(many('[data-local]').map(el=>Number(el.dataset.local)),o.numbers);
        for(const n of o.numbers){
          one('[data-local="'+n+'"]').click();
          await wait(o.model,n);
          check(o.model,n);choices++;
        }
      }
    }
    return {files:files.length,origins,choices};
  },{files,manifests,references,mechanisms});
  assert.deepEqual(results,{files:123,origins:91,choices:119});
  await page.setViewportSize({width:390,height:844});
  await page.goto(base+'#mechanism/embedding_tokenization/timestamp_embed?from=patchtst');
  await ready('patchtst',6);
  await page.click('[data-source=informer]');
  await ready('informer',4);
  await page.click('[data-local="8"]');
  await ready('informer',8);
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.click('[data-zoom="model"]');await page.click('[data-dismiss]');
  await page.setViewportSize({width:1440,height:950});
  console.log('Tier 2 source selection, both diagram modes, code links, reload, filters and mobile passed.',results);
};
