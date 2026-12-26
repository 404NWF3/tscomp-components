'use strict';

// Run after tools/build.py --out dist. CI uses Playwright Chromium. A local
// Chrome can be selected with CHROME_PATH. BASE_URL targets a deployed copy.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '..');
const prefix = '/tscomp-components/';
const dist = path.join(root, 'dist');
const mime = { html: 'text/html', js: 'text/javascript', css: 'text/css', svg: 'image/svg+xml' };

async function serve() {
  assert(fs.existsSync(path.join(dist, 'index.html')), 'Build dist before testing');
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    const file = url.pathname.slice(prefix.length) || 'index.html';
    if (!url.pathname.startsWith(prefix) || !/^(index\.html|assets\/[\w.-]+\.(js|svg|css))$/.test(file)) {
      return res.writeHead(404).end();
    }
    fs.readFile(path.join(dist, file), (error, bytes) => {
      if (error) return res.writeHead(404).end();
      res.writeHead(200, { 'Content-Type': mime[file.split('.').pop()] + '; charset=utf-8' });
      res.end(bytes);
    });
  });
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  return server;
}

async function ready(page, id) {
  await page.locator('#main[data-ready="' + id + '"]').waitFor();
}

async function verifyPool(page) {
  const ids = () => page.locator('#items [data-id]').evaluateAll(els => els.map(el => el.dataset.id));
  const count = async expected => {
    assert.equal(Number(await page.textContent('#total')), expected);
    assert.equal(new Set(await ids()).size, expected);
  };
  await count(63);
  const all = await ids();
  assert.equal(all.length, 63);
  assert.equal(await page.locator('#items .status.fail').count(), 11);
  assert.match(await page.textContent('#counts'), /41\s*\/\s*50/);
  await page.selectOption('#batch', 'coarse');
  await count(50);
  await page.check('#hide');
  await count(44);
  assert.match(await page.textContent('#counts'), /35\s*\/\s*44/);
  await page.uncheck('#hide');
  for (const [key, n] of [['fail',9], ['noop',6], ['pass',41]]) {
    await page.selectOption('#result', key);
    await count(n);
  }
  await page.click('[data-reset]');
  await page.click('[data-model=autoformer]');
  await count(18);
  await page.selectOption('#batch', 'af13');
  await count(13);
  await page.fill('#q', '#999');
  await count(0);
  await page.click('#items [data-reset]');
  await page.click('[data-view=tree]');
  await count(63);
  assert.deepEqual(new Set(await ids()), new Set(all));
  assert.equal((await ids()).length, 68, 'Tree should preserve multi-slot placements');
  assert.equal(await page.locator('.branch').count(), 10);
  await page.click('[data-group=autoformer] [data-slot=encoder]');
  assert.equal(await page.inputValue('#slot'), 'encoder');
  await count(16);
  await page.click('[data-reset]');
  await page.fill('#q', '#5');
  await count(1);
  assert.deepEqual(await ids(), ['af13/5', 'af13/5']);
  await page.click('[data-view=table]');
  await page.locator('#items [data-id="af13/5"]').press('Enter');
  await ready(page, 'af13/5');
}

async function verifyExample(page) {
  assert.deepEqual(await page.locator('#checks .status').allTextContents(), ['失败', '通过']);
  assert.match(await page.textContent('#checks'), /2, 64, 96/);
  await page.locator('#paper [data-point=B]').press('Enter');
  await page.click('[data-mode=assembled]');
  assert.match(await page.textContent('#ref'), /308,194/);
  assert.match(await page.textContent('#focus'), /72/);
  await page.click('#selectors [data-site=A]');
  await page.selectOption('#layer', '2');
  await page.click('[data-toggle=raw]');
  assert.match(await page.textContent('#focus'), /transpose\(-1,2\)/);
  const shared = page.url();
  await page.reload();
  await ready(page, 'af13/5');
  assert.equal(page.url(), shared);
  assert.equal(await page.inputValue('#layer'), '2');
  assert.match(await page.textContent('#focus'), /transpose\(-1,2\)/);
  await page.click('[data-toggle=raw]');
  assert.match(await page.textContent('#focus'), /\[B,96,64\]/);
  await page.click('[data-mode=native]');
  for (const key of ['paper','model','focus','trace']) {
    await page.click('[data-zoom=' + key + ']');
    const plot = page.locator('dialog[open] #sheet svg');
    const before = await plot.evaluate(svg => parseFloat(svg.style.width));
    await page.click('[data-scale="1.25"]');
    assert((await plot.evaluate(svg => parseFloat(svg.style.width))) > before);
    await page.keyboard.press('Escape');
    await page.locator('dialog[open]').waitFor({state:'hidden'});
  }
  await page.keyboard.press('Escape');
  await page.waitForSelector('#items .selected');
  assert.equal(await page.inputValue('#q'), '#5');
  assert.equal(await page.getAttribute('#items .selected', 'data-id'), 'af13/5');
}

// Exercise each actual control in the rendered DOM, and compare with the
// checked-in manifests, independently of the packaged in-browser data.
function walkDefinition(expected) {
  const get = sel => document.querySelector(sel);
  const all = sel => [...document.querySelectorAll(sel)];
  let cases = 0, variants = 0;
  const equal = (actual, wanted, label) => {
    if (JSON.stringify(actual) !== JSON.stringify(wanted)) {
      throw Error(location.hash+' '+label+': '+JSON.stringify(actual)+' vs '+JSON.stringify(wanted));
    }
  };
  const picked = panel => all('#'+panel+' .chosen').map(e=>e.dataset.nodeId).sort();
  const click = sel => get(sel).click();
  equal(get('.heading code').textContent,expected.name,'class');
  equal(get('#architecture .note').textContent.trim(),'边界说明 '+expected.note,'boundary');
  equal(all('#selectors [data-site]').length,expected.sites.length,'positions');
  if (!get('.heading a').href.endsWith('/'+expected.code+'#L'+expected.lines.join('-L'))) throw Error('Wrong code URL');
  for (const site of expected.sites) {
    click('#selectors [data-site="'+site.id+'"]');
    for (let layer=1; layer<=site.layers; layer++) {
      if (site.layers>1) {
        const select = get('#layer');
        equal(select.options.length,site.layers,'layer options');
        select.value=String(layer);
        select.dispatchEvent(new Event('change',{bubbles:true}));
      }
      for (const variant of ['native','assembled',...(site.independent?['independent']:[])]) {
        const raw = variant==='independent';
        const mode = raw?'assembled':variant;
        click(raw?'[data-toggle=raw]':'[data-mode='+mode+']');
        const params = new URLSearchParams(location.hash.split('?')[1]);
        for (const [k,v] of Object.entries({mode,site:site.id,task:site.task,layer:String(layer),raw:raw?'1':null})) {
          equal(params.get(k),v,'URL '+k);
        }
        equal(get('[data-mode][aria-pressed=true]').dataset.mode,mode,'mode');
        equal(get('#selectors .site[aria-pressed=true]').dataset.site,site.id,'site');
        equal(picked('model'),[...site[mode].nodes].sort(),'model highlights');
        equal(picked('paper'),[...site.regions].sort(),'paper highlights');
        equal(get('#ref code').textContent,site[variant].source,'location');
        equal(all('#steps li').map(n=>n.textContent),site[variant].steps,'steps');
        equal(all('#focus svg text').map(n=>n.textContent),site[variant].steps,'focus SVG');
        for (const sel of ['#paper','#model','#focus']) {
          const bounds=get(sel+' svg').getBoundingClientRect();
          if (!(bounds.width>1 && bounds.height>1)) throw Error(location.hash+' blank '+sel);
        }
        if (expected.kind==='standalone' && !raw && mode==='assembled') {
          if (!get('#modelHeading').textContent.includes('独立')) throw Error('Missing standalone label');
        }
        if (raw) { variants++; click('[data-toggle=raw]'); }
        else cases++;
      }
    }
  }
  return {cases,variants};
}

async function verifyInventory(page, base, index) {
  const definitions = new Map();
  for (const key of Object.keys(index.packs)) {
    const [batch, model] = key.split('-');
    assert.match(batch,/^(coarse|af13)$/);
    assert.match(model,/^\w+$/);
    const file = path.join(root,'components',batch,model,'manifest.json');
    for (const d of JSON.parse(fs.readFileSync(file,'utf8')).definitions) definitions.set(d.id,d);
  }
  assert.equal(definitions.size,63);
  let cases=0, variants=0;
  for (const [id, d] of definitions) {
    await page.goto(base+'#item/'+id);
    await ready(page,id);
    const result = await page.evaluate(walkDefinition, d);
    cases += result.cases;
    variants += result.variants;
  }
  assert(cases >= 126 && variants > 0);
  console.log('Checked',definitions.size,'definitions,',cases,'mode/site/layer views and',variants,'independent variants.');
  await page.goto(base+'#item/unknown');
  await page.waitForSelector('#main .empty a');
  await page.click('#main .empty a');
  await page.waitForSelector('#total');
}

async function verifyRecovery(page, base, index) {
  // Block one local bundle on its first request. Recovery should keep the same
  // component selected and display the unresolved state field in its evidence.
  const id='coarse/patchtst/postprocessing';
  const bundle=new URL(index.packs['coarse-patchtst'],base);
  await page.route(bundle.href,route=>route.abort(),{times:1});
  // Reload the pool first to clear the application's in-memory bundle map.
  await page.goto(base+'#pool');
  await page.reload();
  await page.goto(base+'#item/'+id);
  await page.click('[data-retry]');
  await ready(page,id);
  assert.match(await page.textContent('#checks'),/subtract_last/);
}

async function verifyMobile(page, base) {
  await page.setViewportSize({width:390,height:844});
  const fits = async () => assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),
                                  'Horizontal page overflow at '+page.url());
  await page.goto(base+'#pool');
  await page.waitForSelector('#total');
  await fits();
  await page.click('[data-view=tree]');
  await fits();
  await page.fill('#q','#5');
  await page.locator('#items [data-id="af13/5"]').first().click();
  await ready(page,'af13/5');
  await page.click('#selectors [data-site=B]');
  await page.click('[data-mode=assembled]');
  await fits();
  await page.click('[data-zoom=focus]');
  await page.click('[data-dismiss]');
  await page.click('[data-locate=tree]');
  await page.waitForSelector('.branch .selected');
  await fits();
}

async function main() {
  const server = process.env.BASE_URL ? null : await serve();
  let browser;
  try {
    const base = server ? 'http://127.0.0.1:'+server.address().port+prefix : process.env.BASE_URL.replace(/\/+$/,'')+'/';
    const origin = new URL(base);
    assert(['http:','https:'].includes(origin.protocol) && !origin.username && !origin.password);
    browser=await chromium.launch({executablePath:process.env.CHROME_PATH || undefined});
    const page=await browser.newPage({viewport:{width:1440,height:950},serviceWorkers:'block'});
    page.setDefaultTimeout(server ? 6000 : 20000);
    const failures=[];
    page.on('pageerror', e=>failures.push(e.message));
    page.on('response', r=>{if(r.status()>=400) failures.push(r.status()+' '+r.url());});
    await page.route('**/*',route=>{
      const u=new URL(route.request().url());
      if(u.origin===origin.origin && u.pathname.startsWith(origin.pathname)) return route.continue();
      failures.push('Unexpected request: '+u.href);
      return route.abort();
    });
    await page.goto(base);
    await page.waitForSelector('#items table');
    const index=JSON.parse(await page.textContent('#index'));
    assert.equal(Object.keys(index.packs).length,11);
    await verifyPool(page);
    await verifyExample(page);
    await verifyInventory(page,base,index);
    if (server) await verifyRecovery(page,base,index);
    await verifyMobile(page,base);
    assert.deepEqual(failures,[]);
    console.log('Passed table, tree, filters, deep links, graph highlights, zoom and mobile. Revision:',index.rev);
  } finally {
    if (browser) await browser.close();
    if (server) server.close();
  }
}
main().catch(e=>{console.error(e); process.exitCode=1;});
