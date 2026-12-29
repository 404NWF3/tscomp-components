"""Check committed bundles, then emit only static, shareable files."""
from pathlib import Path
import sys
import argparse
import hashlib
import json
import os
import re
import subprocess
from validate import validate
from levels import landmarks
from tier import load_tier, build_tier

ROOT = Path(__file__).resolve().parents[1]

def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<',r'\u003c')

def build(manifests,out,tiers):
    out=out.resolve()
    if out == ROOT or (out.exists() and any(e.name not in {'assets','index.html','.nojekyll'} for e in out.iterdir())):
        raise ValueError('Choose a dedicated site output directory')
    assets=out/'assets'
    assets.mkdir(parents=True,exist_ok=True)
    used=set()
    def emit(name,extension,text):
        binary=text if isinstance(text,bytes) else text.encode()
        signature=hashlib.sha256(binary).hexdigest()[:16]
        f=assets/(name+'.'+signature+'.'+extension)
        used.add(f)
        f.write_bytes(binary)
        return f.relative_to(out).as_posix()
    repo=os.environ.get('GITHUB_REPOSITORY','404NWF3/tscomp-components')
    rev=os.environ.get('GITHUB_SHA')
    if not rev:
        try:rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError):rev='main'
    assert re.fullmatch(r'[\w.-]+/[\w.-]+',repo) and re.fullmatch(r'[a-f0-9]{40}|main',rev)
    index=dict(repo=repo,rev=rev,rows=[],packs={})
    for m in sorted(manifests, key=lambda m:(m['model'],m['batch']!='coarse')):
        folder=f"components/{m['batch']}/{m['model']}"
        key=m['batch']+'-'+m['model']
        data={k:v for k,v in m.items() if k not in ('files','generator','nn_viz')}
        data['paper']={**m['paper'],'image':emit('paper-'+m['model'],'png',(ROOT/'papers'/(m['model']+'.png')).read_bytes())}
        data['svg']={file:(ROOT/folder/file).read_text(encoding='utf8') for file in m['files'] if file.endswith('.svg')}
        index['packs'][key]=emit(key,'js','window.packs['+encode(key)+']='+encode(data)+';\n')
        for d in m['definitions']:
            summary={k:d[k] for k in ('id','role','slots','name','kind','evidence','code','lines','caveat') if k in d}
            if m['batch']=='coarse':summary['units']=landmarks(d)
            summary.update(model=m['model'],title=m['name'],batch=m['batch'],folder=folder,pack=key,
                           paper=m['paper']['title'],locations=sum(x['layers'] for x in d['sites']))
            index['rows'].append(summary)
    index['tier']=build_tier(*tiers,emit,encode)
    web=ROOT/'web'
    html=(web/'index.html').read_text(encoding='utf8')
    for filename in ('app.js','tier.js','landscape.js','style.css','tier.css','logo.svg'):
        src=web/filename
        url=emit(src.stem,src.suffix[1:],src.read_text(encoding='utf8'))
        html=html.replace('%%'+filename+'%%',url)
    html=html.replace('%%INDEX%%',encode(index))
    assert '%%' not in html
    (out/'index.html').write_text(html,encoding='utf8')
    (out/'.nojekyll').touch()
    for old in assets.iterdir():
        if old.is_file() and old not in used and re.search(r'\.[0-9a-f]{16}\.(?:js|css|svg|png)$',old.name):
            old.unlink()
    print('Built',len(index['tier']['groups']),'mechanisms,',len(index['tier']['rows']),
          'implementations and',len(index['rows']),'archived definitions at',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if not __debug__:sys.exit('Run validation without Python optimization')
    bundles=validate(ROOT)
    tiers=load_tier(ROOT,bundles)
    if args.out or not args.check:build(bundles,args.out or ROOT/'dist',tiers)
