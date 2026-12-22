"""Write every canonical contraction and the four conserved columns to a readable catalogue."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys

OLD=Path.cwd()

from export9 import latex


def read(path):
    return json.loads(path.read_bytes())


def main(base,out):
    out.mkdir()
    kernel=read(base/'div/kernel.json')
    families={0:[()],2:[(2,),(1,1)],4:[(2,2),(2,1,1),(1,1,1,1),(4,),(3,1)]}
    counts={}
    with (out/'candidates4D.csv').open('x',newline='',encoding='utf-8-sig') as stream:
        csvout=csv.writer(stream)
        csvout.writerow(['total_degree','family','canonical_orbit','independent','phase1_id','metric','order2','order4_A','order4_B','tensor_latex'])
        for deg,famlist in families.items():
            lift=read(base/'lift'/f'order{deg}.json')
            cols=lift['raw_ids']
            nker=len(kernel[str(deg)]['kernel'])
            weights={(tuple(cols[i][0]),cols[i][1],j):v for i,j,v in kernel[str(deg)]['raw_conserved']}
            count=Counter()
            for family in famlist:
                name='D'+''.join(map(str,family)) if family else 'g'
                src=base/'syntax_extra' if family in [(3,1),(4,)] else OLD/'syntax4'
                cert=read(src.parent/(src.name+'_cert')/(name+'_basis.json'))
                for row in read(src/(name+'_orbits.json')):
                    ix=row['id']
                    active=[weights.get((family,ix,j),'0') for j in range(nker)]
                    coefs=['0']*4
                    offset={0:0,2:1,4:2}[deg]
                    for j,w in enumerate(active):
                        coefs[offset+j]=w
                        if w!='0': count[(name,j)]+=1
                    csvout.writerow([deg,name,ix,int(ix in cert['pivots']),row.get('phase1_name',''),
                                     *coefs,latex(family,row['slot_pairs'])])
            counts[str(deg)]={f'{name}/{j}':v for (name,j),v in sorted(count.items())}
    with (out/'summary.json').open('x') as f:
        json.dump(dict(nonzero_by_family_direction=counts,csv_sha256=hashlib.sha256((out/'candidates4D.csv').read_bytes()).hexdigest()),f,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    main(a.base,a.out)
