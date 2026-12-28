from summary import read, SEEDS, CELLS, RADII, contrasts
from statistics import mean
from pathlib import Path
import csv
d=Path(__file__).parent/'data'
g=read(d/'scores.csv')
with (d/'calibration_scan.csv').open(encoding='utf-8-sig') as f:
    cal=[r for r in csv.DictReader(f) if float(r['alpha'])==1]
for c in ('AAB','BAB'):
    y=[float(r['R']) for r in cal if r['cell']==c]
    print(c,'R(Y)',y,mean(y))
    for radius in RADII:
        q=[g[s,c,radius,'base',-1] for s in SEEDS]
        print(c,radius,'NNN,NCC,CNN,CCC',*[mean(x[k] for x in q)/50 for k in ('NNN','NCC','CNN','CCC')])
        print('N and C swap',*[mean(contrasts(x)[k] for x in q) for k in ('swap_N','swap_C')])
for radius in RADII:
    v=[contrasts(g[s,c,radius,'base',-1]) for s in SEEDS for c in CELLS]
    print(radius,'C larger',sum(x['swap_C']>x['swap_N'] for x in v))
