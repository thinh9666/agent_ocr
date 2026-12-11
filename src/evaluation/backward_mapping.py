"""Map UVDoc OCR polygons back to the original image (not GT forward).

Grid: normalized (x,y), align_corners=True, [H,W,2] or [1,H,W,2].
Coordinates are pixel centers. Sizes are (height, width).
Requires numpy. No Paddle dependency for mapping or graph preparation.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np


def _grid_array(grid):
    grid = np.asarray(grid)
    if grid.ndim == 4 and grid.shape[0] == 1:
        grid = grid[0]
    if grid.ndim != 3 or grid.shape[-1] != 2 or min(grid.shape[:2]) < 2:
        raise ValueError('Expected dense grid [H,W,2] or [1,H,W,2]')
    return grid


def map_points(points, grid, original_hw, *, tolerance=1e-6):
    """Map rectified-image (x,y) points to source pixel coordinates.

    Raises on out-of-domain points or samples outside source; never silently
    clips predictions. Assumes no external rotation/crop/resize of coordinates.
    """
    b = _grid_array(grid)
    h, w = b.shape[:2]
    hs, ws = original_hw
    if min(hs, ws) < 2:
        raise ValueError('Source dimensions must be >= 2')
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError('Expected finite [K,2] points')
    if np.any(p < -tolerance) or np.any(p > np.array([w-1,h-1])+tolerance):
        raise ValueError('Point outside rectified pixel-center domain')
    x, y = np.clip(p, [0,0], [w-1,h-1]).T
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0+1,w-1), np.minimum(y0+1,h-1)
    dx, dy = (x-x0)[:,None], (y-y0)[:,None]
    q = ((1-dx)*(1-dy)*b[y0,x0] + dx*(1-dy)*b[y0,x1]
         + (1-dx)*dy*b[y1,x0] + dx*dy*b[y1,x1])
    if not np.isfinite(q).all() or np.any(np.abs(q)>1+tolerance):
        raise ValueError('Grid maps point outside source image or is nonfinite')
    return (np.clip(q,-1,1)+1)*0.5*np.array([ws-1,hs-1])


def map_polygon(polygon, grid, original_hw, *, edge_step=4.0):
    """Sample closed polygon edges, then map; returns open ring [K,2].

    edge_step is maximum spacing in rectified pixels. Polygon may have more
    than four vertices afterward. No geometry repair or silent dropping.
    """
    p = np.asarray(polygon, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p)<3 or not np.isfinite(p).all():
        raise ValueError('Expected finite polygon [K,2], K>=3')
    if not np.isfinite(edge_step) or edge_step <= 0:
        raise ValueError('edge_step must be positive')
    if np.array_equal(p[0],p[-1]):
        p = p[:-1]
    if len(np.unique(p,axis=0))<3:
        raise ValueError('Polygon needs three distinct points')
    samples = []
    for a,c in zip(p,np.roll(p,-1,axis=0)):
        n = max(1,int(np.ceil(np.linalg.norm(c-a)/edge_step)))
        samples.append(a+np.arange(n)[:,None]/n*(c-a))
    return map_points(np.concatenate(samples),grid,original_hw)


def export_grid_graph(source: Path, destination: Path):
    """Experimental: add a second fetch to a COPY of the supplied PIR graph.

    Detect grid tensor by operator, preserve original image fetch and weights.
    Runtime acceptance must be tested using local Paddle Inference.
    """
    source, destination = Path(source), Path(destination)
    if source.resolve()==destination.resolve():
        raise ValueError('Never overwrite original model graph')
    graph = json.loads(source.read_text(encoding='utf-8'))
    ops = graph['program']['regions'][0]['blocks'][0]['ops']
    samplers = [o for o in ops if o['#']=='1.grid_sample']
    fetches = [o for o in ops if o['#']=='1.fetch']
    if len(samplers)!=1 or len(fetches)!=1:
        raise ValueError('Unexpected UVDoc graph layout')
    sampler, fetch = samplers[0], fetches[0]
    attrs = {a['N']:a['AT']['D'] for a in sampler['A']}
    if attrs.get('align_corners') is not True or attrs.get('mode')!='bilinear':
        raise ValueError('Unexpected sampling convention')
    if fetch['I'] != [{'%':sampler['O'][0]['%']}]:
        raise ValueError('Original fetch does not point to sampled image')
    grid_id = sampler['I'][1]['%']
    outputs = [v for o in ops for v in (o['O'] if isinstance(o.get('O'),list) else [o['O']] if isinstance(o.get('O'),dict) else []) if '%' in v]
    grid_value = next(v for v in outputs if v['%']==grid_id)
    if grid_value['TT']['D'][1][-1]!=2:
        raise ValueError('Unexpected dense grid shape')
    extra = copy.deepcopy(fetch)
    extra['I'] = [{'%':grid_id}]
    extra['O'] = [copy.deepcopy(grid_value)]
    extra['O'][0]['%'] = max(v['%'] for v in outputs)+1
    for a in extra['A']:
        if a['N']=='name': a['AT']['D']='fetch_name_1'
        if a['N']=='col': a['AT']['D']=1
    ops.append(extra)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('x',encoding='utf-8') as f:
        json.dump(graph,f,separators=(',',':'))
    return grid_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    patch = sub.add_parser('export-graph')
    patch.add_argument('source',type=Path)
    patch.add_argument('destination',type=Path)
    mapping = sub.add_parser('map')
    mapping.add_argument('--grid',type=Path,required=True)
    mapping.add_argument('--polygons',type=Path,required=True,help='JSON array of polygons, each an array of [x,y] pairs')
    mapping.add_argument('--output',type=Path,required=True)
    mapping.add_argument('--original-height',type=int,required=True)
    mapping.add_argument('--original-width',type=int,required=True)
    mapping.add_argument('--edge-step',type=float,default=4)
    args = parser.parse_args()
    if args.command=='export-graph':
        print('Grid tensor ID:',export_grid_graph(args.source,args.destination))
        return
    grid = np.load(args.grid,allow_pickle=False)
    polygons = json.loads(args.polygons.read_text(encoding='utf-8'))
    result = []
    for i,p in enumerate(polygons):
        try:
            result.append({'index':i,'polygon':map_polygon(p,grid,(args.original_height,args.original_width),edge_step=args.edge_step).tolist(),'error':None})
        except ValueError as exc:
            result.append({'index':i,'polygon':None,'error':str(exc)})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2)


if __name__=='__main__':
    main()
