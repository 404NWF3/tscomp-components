// Local export only. Graphviz routes edges, nn_viz renders the labelled nodes.
const {instance} = require('@viz-js/viz');
const fs = require('node:fs');
instance().then(viz=>{
  const input=JSON.parse(fs.readFileSync(0,'utf8'));
  const result = input.map(({horizontal,nodes})=>{
    const names=new Set(nodes.map(n=>n[0]));
    const q=JSON.stringify;
    const body=nodes.map(([id,_,__,parents])=>{
      return [q(id),...parents.map(src=>{
        if (!names.has(src)) throw Error('Missing node '+src);
        return q(src)+' -> '+q(id);
      })].join(';');
    }).join(';');
    const graph=viz.renderJSON('digraph G { graph[rankdir='+(horizontal?'LR':'BT')+',nodesep=0.32,ranksep='+(horizontal?0.42:0.34)+',splines=spline]; node[width='+(horizontal?'1.97':'2.74')+',height='+(horizontal?0.78:0.71)+',shape=box,fixedsize=true,label=""];edge[arrowsize=.85];'+body+'}');
    const [, ,w,h]=graph.bb.split(',').map(Number);
    return ({w,h,nodes:Object.fromEntries(graph.objects.map(o=>[o.name,o.pos.split(',').map(Number)])),edges:graph.edges.map(e=>e.pos)});
  });
  process.stdout.write(JSON.stringify(result));
});
