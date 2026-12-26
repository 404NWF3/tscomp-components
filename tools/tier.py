"""Build-time checks for the self-contained tier2 snapshot, no external model runtime."""
from collections import Counter
import json
import ast
import re
from validate import (MODELS, SLOTS, PRIVATE, HEX, checked_bytes, check_svg, require, unique_fields)

def load_tier(root,archive):
    base=root/'tier2'
    for p in [base,*base.rglob('*')]:
        require(not p.is_symlink(),'symlink in tier2')
    def unpack(blob):
        require(not PRIVATE.search(blob) and not re.search(r'(?i)https?:|javascript:|<script|\.\./',blob),
                'unexpected private data, link or script in tier2')
        return json.loads(blob,object_pairs_hook=unique_fields)
    pool=unpack((base/'pool.json').read_text(encoding='utf8'))
    require(set(pool['generators'])=={f'{name}.py' for name in
                        ('export_tier','tier_native','tier_links','tier_local','tier_assembly','focus')},'tier generators')
    for name,sha in pool['generators'].items():checked_bytes(root/'tools'/name,sha)
    require(len(pool['receipts'])==12 and all(HEX.fullmatch(v) for v in pool['receipts'].values()),'tier receipts')
    require(set(pool['manifests'])==MODELS,'fine model list')
    inventory={base/'pool.json'}
    old={m['model']:m for m in archive if m['batch']=='coarse'}
    models={}
    for key,digest in pool['manifests'].items():
        path=base/key
        inventory.add(path/'manifest.json')
        m=unpack(checked_bytes(path/'manifest.json',digest).decode('utf8'))
        require(key==m['model'] and HEX.fullmatch(m['verify_digest']) and HEX.fullmatch(m['plan_digest']),key)
        l2=m['l2']
        require(l2['shape_ok'] and l2['allclose'] and l2['out_shape']==l2['ref_shape']==[2,24,7]
                and 0<=l2['max_abs']<1e-5 and not l2['error'],key+' reassembly')
        def load(name):
            inventory.add(path/name)
            text=checked_bytes(path/name,m['files'][name]).decode('utf8')
            require(not PRIVATE.search(text),name+' private reference')
            return text
        ast.parse(load('code/assembled_model.py'))
        asm=load('figures/assembled.svg')
        available=check_svg(asm)[0]
        def old_nodes(figure):
            return check_svg((root/'components'/'coarse'/key/'figures'/(figure+'.svg')).read_text(),figure=='paper')[0]
        native=old_nodes('forecast-native')
        paper=old_nodes('paper')
        pack={'svg':{'assembled':asm},'rows':m['rows'],'l2':l2,'model':key}
        models[key]=pack
        assigned=set()
        for i,row in enumerate(m['rows'],1):
            filename=row['file']
            require(row['number']==i and re.fullmatch(f'sub_{i:02}_(pre|emb|enc|dec|post)_'+r'\w+\.py',filename),
                    key+' component filename '+filename)
            require(row['slot'] in SLOTS and row['title'] and all(row['l1'].values()),filename+' evidence')
            tree=ast.parse(load('code/'+filename))
            require(any(isinstance(c,ast.ClassDef) and c.name==row['name'] and [c.lineno,c.end_lineno]==row['lines']
                        for c in tree.body),filename+' class line reference')
            local=load(f'figures/s{i:02}.svg')
            require(row['steps']==check_svg(local)[1] and len(row['steps'])>=3,filename+' stale local figure')
            pack['svg'][str(i)]=local
            nodes=set(row['nodes'])
            require(nodes and nodes<=available and not assigned&nodes,filename+' assembled position')
            assigned|=nodes
            a=row['native']
            require(a['sites'] and a['slot'] in SLOTS and a['nodes'] and set(a['nodes'])<=native
                    and set(a['regions'])<=paper,filename+' native position')
            for site in a['sites']:
                d=next(r for r in old[key]['definitions'] if r['slots']==[a['slot']])
                lens=next(s['native'] for s in d['sites'] if s['id']==site)
                require(all(0<=n<len(lens['steps']) for n in a['steps']),filename+' invalid native step')
        require(len(m['files'])==2+2*len(m['rows']),key+' file count')
    require(sum(len(m['rows']) for m in models.values())==123,'tier2 subcomponents')
    require(inventory=={f for f in base.rglob('*') if f.is_file()},'tier2 public file inventory')
    groups=pool['mechanisms']
    require(len(set(g['id'] for g in groups))==43 and
            Counter(g['slot'] for g in groups)==dict(zip(SLOTS,[7,8,13,10,5])),'mechanism identity or slot counts')
    pairs=instances=0
    for g in groups:
        require(g['id']==g['slot']+'/'+g['key'] and re.fullmatch(r'[a-z0-9_]+',g['key']) and g['title'],g['id'])
        o=g['origins']
        require(o and len({r['model'] for r in o})==len(o),g['id']+' duplicate source')
        for r in o:
            nums=r['numbers']
            require(len(nums)==len(set(nums)) and (nums or r['note']) and r['records'] and
                    all(1<=n<=len(models[r['model']]['rows']) for n in nums),g['id']+' invalid binding')
            pairs+=1
            instances+=len(r['records'])
    require((pairs,instances)==(91,92),'mechanism origins')
    print('Validated 43 mechanisms, 92 records, 91 source choices, 123 fine implementations.')
    return groups,models

def build_tier(groups,models,emit,encode):
    # Code and diagrams stay in the per-model chunk. Only its lightweight
    # search index and provenance links are needed on the pool page.
    index=dict(groups=[],rows=[],packs={})
    for group in groups:
        brief={**group,'origins':[]}
        for o in group['origins']:
            key=o['model']
            brief['origins'].append(dict(model=key,numbers=o['numbers'],count=len(o['records'])))
            models[key].setdefault('records',{})[group['id']]=o
        index['groups'].append(brief)
    for key,m in models.items():
        pack='tier2-'+key
        index['packs'][pack]=emit(pack,'js','window.packs['+encode(pack)+']='+encode(m)+';\n')
        for row in m['rows']:
            index['rows'].append(dict(model=key,**{k:row[k] for k in
                ('number','name','slot','file','title','alias')}))
    return index
