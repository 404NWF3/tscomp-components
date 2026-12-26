"""Map experiment sites to printed regions. Missing features stay unmarked."""
from html import escape
from crops import CROPS
from insights import CROSSFORMER

FIGURES = {**CROPS, 'crossformer': CROSSFORMER}
SLOT_REGIONS = {'autoformer': ['init', '', 'ac ed1 ef ed2', 'self dd1 cross dd2 df dd3 trend', 'pred'],
 'crossformer': ['', 'dsw', 'tsa s', 'd1 d2 d3 sum', ''],
 'dlinear': ['ma r', '', 's t', '', 'y'],
 'fedformer': ['init', '', 'feb ed1 ef ed', 'db d1 att d2 ff d t', 'y'],
 'informer': ['', 'emb q', 'a ds', 'm d y', ''],
 'itransformer': ['', 'inv emb', 'att norm ff norm2', '', 'y'],
 'nonstationary_transformer': ['stat norm project', 'emb', 'enc', 'dec', 'denorm'],
 'patchtst': ['n', 'p e', 'a', '', 'h r'],
 'timemixer': ['down', 'emb', 'dec s t ff res', '', 'p sum'],
 'timesnet': ['', 'emb', 'fft weight reshape inc flat sum res', '', 'y']}
HISTORY = ['init ed1 ed2 dd1 dd2 dd3',
 'init',
 '',
 'ac self cross',
 'ef df',
 'ac ed1 ef ed2',
 '',
 'ac ed1 ef ed2',
 'self dd1 cross dd2 df dd3',
 'self dd1 cross dd2 df dd3 trend',
 'pred',
 '',
 '']

def overlay(width,height,label,regions):
    # No pixels are changed. The site places the hash-pinned image behind these regions.
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" class="original" aria-label="{escape(label)}"><title>{escape(label)}</title>']
    for key,boxes in regions.items():
        if not boxes:continue
        parts.append(f'<g class="nn-node" data-node-id="{key}">')
        for x,y,w,h in boxes:
            assert min(x,y)>=0 and min(w,h)>0 and x+w<=1 and y+h<=1
            parts.append(f'<rect x="{width*x:.2f}" y="{height*y:.2f}" width="{width*w:.2f}" height="{height*h:.2f}" rx="5" fill="none"/>')
        parts.append('</g>')
    return ''.join(parts)+'</svg>\n'
