"""Export audited concepts AND the independent fine implementations without importing models."""
from pathlib import Path
from collections import defaultdict
import json
import ast
import hashlib
import argparse
import sys
import tempfile
import shutil
from validate import SLOTS
from tier_native import locate, POSITIONS

ROOT=Path(__file__).resolve().parents[1]
def read(p): return json.loads(p.read_text(encoding='utf8'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d): p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')

def concepts(src):
    from tier_links import TITLES, LINKS
    audit=src/'03_mechanism_dedup_pool'
    summary=read(audit/'tier2_llm_audit_summary.json')
    raw=defaultdict(list)
    for model in summary['models']:
        v=read(audit/(model+'_expansion.json'))
        for part,items in v.items():
            if not part.endswith('_subcomponents'):continue
            for item in items:
                raw[item['parent_slot'],item['canonical_mechanism'],model].append({
                    k:item[k] for k in ('name','description','source_location','sub_dimension_11d')})
    result=[]
    for slot in SLOTS:
        for key,models in summary['slot_unique_mechanisms'][slot].items():
            origins=[]
            for model in dict.fromkeys(models):
                numbers,note=LINKS[slot,key,model]
                origins.append(dict(model=model, numbers=numbers, note=note, records=raw.pop((slot,key,model))))
            result.append(dict(id=slot+'/'+key,slot=slot,key=key,title=TITLES[slot,key],origins=origins))
    assert not raw and len(result)==len(TITLES)==43
    assert sum(len(c['origins']) for c in result)==len(LINKS)==91
    assert sum(len(o['records']) for c in result for o in c['origins'])==92
    return result

def write_bundle(dest,src,model,evidence):
    from tier_local import LOCAL, local_svg
    from tier_assembly import assembly, nodes_for
    d=next((src/'02_models_components').glob('??_'+model))
    path=dest/model
    code=path/'code';fig=path/'figures'
    code.mkdir(parents=True);fig.mkdir()
    plan=read(d/'02_plan.json')['components']
    verify=read(d/'verify_history.json')['final']
    l2=verify['l2_reassembly']
    assert l2['max_abs']==evidence['final_l2_max_abs'] and verify['l1_pass_count']==evidence['final_l1_pass']
    assert verify['all_pass']==evidence['final_all_pass'] and verify['ast_audit']['ast_clean']
    assert len(POSITIONS[model])==len(plan)==len(verify['l1_subcomponents'])
    assert {p.name for p in (d/'components').glob('*.py')}=={'assembled_model.py',*(row['filename'] for row in plan)}
    for f in (d/'components').glob('*.py'):
        assert not f.is_symlink()
        (code/f.name).write_text(f.read_text(encoding='utf8'),encoding='utf8')
    (fig/'assembled.svg').write_text(assembly(model),encoding='utf8')
    rows=[]
    for n,(p,r) in enumerate(zip(plan,verify['l1_subcomponents'],strict=True),1):
        assert n==p['index']==r['index']
        for k in ('filename','parent_slot','class_name'):
            assert p[k]==r[k], (model,n,k)
        filename=p['filename']
        name='Encoder' if (model,n)==('fedformer',4) else p['class_name']
        tree=ast.parse((code/filename).read_text())
        cls=next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name==name)
        title,steps=LOCAL[model,n]
        (fig/f's{n:02}.svg').write_text(local_svg(model,n),encoding='utf8')
        l1={k:r[k] for k in ('file_exists','ast_imported','invoked_in_forward','standalone_ok','shape_ok','allclose')}
        rows.append(dict(number=n,title=title,name=name,slot=p['parent_slot'],file=filename,
                         lines=[cls.lineno,cls.end_lineno],alias=p['canonical_mechanism'],native=locate(model,n),
                         nodes=nodes_for(model,n),steps=steps,l1=l1))
    hashes={f.relative_to(path).as_posix():digest(f) for f in sorted(path.rglob('*')) if f.is_file()}
    dump(path/'manifest.json',dict(model=model,rows=rows,l2=l2,files=hashes,
         plan_digest=digest(d/'02_plan.json'),verify_digest=digest(d/'verify_history.json')))

def export(src,dest):
    pool=concepts(src)
    report=src/'04_verification_and_report/tier2_fine_equiv_summary.json'
    summary=read(report)
    for key in POSITIONS:
        write_bundle(dest,src,key,summary['models'][key])
    receipts={f.name:digest(f) for f in (src/'03_mechanism_dedup_pool').glob('*.json')}
    receipts[report.name]=digest(report)
    generators={name+'.py':digest(ROOT/'tools'/(name+'.py')) for name in
                ('export_tier','tier_native','tier_links','tier_local','tier_assembly','focus')}
    manifests={name:digest(dest/name/'manifest.json') for name in POSITIONS}
    dump(dest/'pool.json',dict(mechanisms=pool,receipts=receipts,generators=generators,manifests=manifests))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',required=True,type=Path,help='TSCOMP root with nn_viz and tier2_components')
    path=ap.parse_args().source.resolve()
    sys.path.insert(0,str(path))
    with tempfile.TemporaryDirectory() as t:
        dest=Path(t)
        export(path/'tier2_components',dest)
        out=ROOT/'tier2'
        for f in out.rglob('*'):
            if f.is_file() and not (dest/f.relative_to(out)).is_file():
                raise ValueError('Unexpected local file: '+str(f))
        shutil.copytree(dest,out,dirs_exist_ok=True)
    print('Exported 10 fine models, 123 implementations and 43 mechanism groups.')
