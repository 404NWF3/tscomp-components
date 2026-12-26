"""Export one or more reviewed component bundles from a local TSCOMP workspace.

Usage: python3 tools/export.py --source .. [--batch coarse --model patchtst]
No experimental Python module is imported or executed.
"""
import argparse
import ast
import hashlib
import json
import re
import sys
import tempfile
import shutil
from pathlib import Path
from papers import FIGURES, HISTORY, SLOT_REGIONS, overlay
from insights import INSIGHTS
import struct

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf8'))
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
SLOTS=['preprocessing','embedding_tokenization','encoder','decoder','postprocessing']
LENSES=['native','assembled','independent']
TAGS={'self_comparison':'同一张量自比较','adapter_check_only':'适配结果另列',
      'check_boundary':'比较边界待核','round_trip':'归一化可逆性','shared_final_output':'与另一槽位共用最终输出',
      'wrapper_injects_pred_len':'装配器注入 pred_len'}
LINKS={'1':'F','2':'F','3':'F','4':'0 F','5':'0b F','6':'A B','7':'B F',
       '8':'B C','9':'D E','10':'E','11':'F','12':'','13':''}

def config(path,key):
    func='make_'+(key if key in ('patchtst','dlinear') else 'tslib')+'_cfg'
    fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==func)
    ret=next(n.value for n in fn.body if isinstance(n,ast.Return))
    if isinstance(ret,ast.Dict):return ast.literal_eval(ret)
    return {kw.arg:ast.literal_eval(kw.value) for kw in ret.keywords}

def paper_sites(hist,k,n,boxes):
    if hist:
        if k in ('1','4','5'):return [HISTORY[int(k)-1].split()[n]]
        return HISTORY[int(k)-1].split()
    return boxes[SLOTS.index(k)].split()

def detail_check(d):
    out={k:d[k] for k in ['expected_shape','got_shape','checkpoint','allclose','max_abs','error','shape_ok',
                         'failure_category','verdict','with_adapter_max_abs','with_adapter_allclose','note']
         if k in d}
    if d.get('checks'):out['checks']=[detail_check(t) for t in d['checks']]
    if d.get('weight_transfer'):out['weights']={k:d['weight_transfer'].get(k) for k in ('mapped','total')}
    return out

def export(src,batch,key,recipe,dest):
    import nn_viz, draw
    from focus import focus
    exp=src/'component_equivalence'
    fixtures=exp/'06_component_pool/fixtures'
    coverage=read(fixtures/'coverage.json')
    baseline=read(fixtures/'baseline.json')
    meta=coverage['models'][key]
    model=next(m for m in baseline['coarse']['models'] if m['model_key']==key)
    hist=batch=='af13'
    title=meta['name']
    coarse=exp/'02_decomposed_components_10'
    archive=exp/'03_autoformer_leaf_composability'
    path=archive if hist else coarse/key
    verifier=(archive/'verify_autoformer_composability.py') if hist else (coarse/'verify_coarse_two_layer.py')
    report_file=path/('autoformer_composability_report.json' if hist else '04_two_layer_verify.json')
    report=read(report_file)
    cfg=report['config'] if hist else config(coarse/'verify_coarse.py',key)
    if not hist:
        assert report==read(coarse/'two_layer_summary.json')[key]
        original=read(path/'03_decomposition.json')
        for f in original['files']:
            assert (path/'code'/f['path']).read_text()==f['content'].replace('\r\n','\n')
    code=path/('original_13_components' if hist else 'code')
    for f in sorted(code.rglob('*.py')):
        assert not f.is_symlink()
        target=dest/'code'/f.relative_to(code)
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_text(f.read_text())
    fig=dest/'figures'
    fig.mkdir()
    source=exp/meta['native']
    paper,page,regions=FIGURES[key]
    boxes=SLOT_REGIONS[key]
    png=ROOT/'papers'/(key+'.png')
    width,height=struct.unpack('>II',png.read_bytes()[16:24])
    catalog=next(d for d in read(src/'articles/TSCOMP_sources/catalog.json') if d['ref']==meta['paper'])
    source_info=dict(title=model['paper_title'],url=model['pdf_url'],ref=paper,page=page,project=catalog['code'],
                     map='figures/paper.svg',source=source.name,digest=digest(source),
                     image_digest=digest(png),insight=INSIGHTS[key])
    (fig/'paper.svg').write_text(overlay(width,height,title+' · '+paper,regions))
    graphs={}
    for task,views in recipe['graphs'].items():
        args={'configs.'+k:v for k,v in cfg.items()}
        if task!='forecast':args['configs.task_name']=task
        cls={'dlinear':'DLinearBackbone','patchtst':'PatchTSTBackbone'}.get(key,'Model')
        raw=nn_viz.parse_file(source,class_name=cls,init_kwargs=args if cls=='Model' else cfg,auto_zoom=True)
        trace=nn_viz.render_paper_svg(raw)
        assert raw.nodes and str(src) not in trace
        (fig/f'{task}-trace.svg').write_text(trace)
        graphs[task]={'trace':f'figures/{task}-trace.svg','trace_nodes':len(raw.nodes)}
        for mode,nodes in views.items():
            fname=task+'-'+mode+'.svg'
            ids={q[0] for q in nodes}
            assert len(ids)==len(nodes) and all(set(q[3])<=ids for q in nodes)
            (fig/fname).write_text(draw.overview('af13' if hist else key,task,mode,nodes))
            graphs[task][mode]='figures/'+fname
    rows=[]
    for row in coverage['definitions']:
        if not (row['model']==key and row['id'].startswith(batch+'/')):continue
        local=row['id'].split('/')[-1]
        item=recipe['items'][local]
        impl=exp/row['file']
        fpath='code/'+str(impl.relative_to(code))
        assert (dest/fpath).read_text()==impl.read_text()
        cls=next(c for c in ast.parse(impl.read_text()).body if isinstance(c,ast.ClassDef) and c.name==row['name'])
        assert row['lines']==[cls.lineno,cls.end_lineno]
        data={k:row[k] for k in ['id','model','name','slots','kind','evidence','lines']}
        data.update(code=fpath,round=None,role=item['role'],note=item['note'],sites=[])
        if hist:
            data['tests']=[]
            for ref in LINKS[local].split():
                for test,val in report['composability_tests'].items():
                    if test.startswith('Test'+ref+'_'):
                        data['tests'].append({'id':test,**{k:v for k,v in val.items() if k!='diagnosis'}})
        else:
            check=report['layer1_slots'][local]
            assert check['is_noop']==(row['kind']=='noop')
            assert (check['verdict']=='PASS')==(row['evidence']=='L1 通过')
            data['l1']=detail_check(check)
            data['caveat']=TAGS.get(model['l1'][local]['evidence_note'])
            spec=next(c for c in original['components'] if c['name']==local)
            data['interface']=[spec['input_spec'],spec['output_spec']]
        for i,site in enumerate(item['sites']):
            part={k:site[k] for k in ['id','label','layers','task']}
            part['regions']=paper_sites(hist,local,i,boxes)
            if key=='informer' and local=='embedding_tokenization':
                part['regions']=[['x'],['q']][i]
            part['regions']=[rid for rid in part['regions'] if regions[rid]]
            for mode in LENSES:
                if not site.get(mode):continue
                nodes,ref,steps=site[mode]
                assert len(steps)>=3 and all(isinstance(s,str) for s in steps)
                name=f'{local}-{site["id"]}-{mode}.svg'
                (fig/name).write_text(focus(steps,mode,model=key,component=local,site=site['id']))
                part[mode]=dict(nodes=nodes,source=ref,steps=steps,detail='figures/'+name)
            data['sites'].append(part)
        rows.append(data)
    hashes={str(p.relative_to(dest)):digest(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    recipe_file='recipes_hist.py' if hist else ('recipes_a.py' if key in recipes_a.RECIPES else 'recipes_b.py')
    deps={name:digest(ROOT/'tools'/name) for name in (recipe_file,'papers.py','insights.py','crops.py','draw.py','focus.py','export.py')}
    runs=baseline['af13']['source_run_label'] if hist else model['run_label']
    meta_out=dict(schema_version=1,batch=batch,model=key,name=title,run=runs,paper=source_info,config=cfg,
                  verifier=verifier.name,verifier_digest=digest(verifier),report=report_file.name,report_digest=digest(report_file),
                  graphs=graphs,definitions=rows,files=hashes,generator=deps,
                  nn_viz={p.name:digest(p) for p in sorted((src/'nn_viz').glob('*.py'))})
    if not hist:
        meta_out.update(wrapper=meta['wrapper'],l2_spans=meta['l2_spans'],l2=detail_check(report['layer2_reassembly']))
    else:meta_out.update(wrapper=None,l2_spans=[[389,400]])
    (dest/'manifest.json').write_text(json.dumps(meta_out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(batch,key,len(rows),'definitions',len(hashes),'assets')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',required=True,type=Path)
    ap.add_argument('--batch',choices=['coarse','af13'])
    ap.add_argument('--model')
    args=ap.parse_args()
    import recipes_a,recipes_b,recipes_hist
    sys.path.insert(0,str(args.source.resolve()))
    count=0
    for name,recipe in {**recipes_a.RECIPES,**recipes_b.RECIPES,**recipes_hist.RECIPES}.items():
        batch,key=('af13','autoformer') if name=='af13' else ('coarse',name)
        if args.batch and args.batch!=batch or args.model and args.model!=key:continue
        with tempfile.TemporaryDirectory() as folder:
            src=Path(folder)
            export(args.source.resolve(),batch,key,recipe,src)
            out=ROOT/'components'/batch/key
            if out.exists():
                for f in out.rglob('*'):
                    if f.is_file() and not (src/f.relative_to(out)).is_file():
                        raise ValueError(f'Unexpected file, review before export: {f}')
            shutil.copytree(src,out,dirs_exist_ok=True)
        count+=1
    if not count:ap.error('No matching bundle')
