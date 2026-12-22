"""Render all contraction representatives and every coefficient of the final tensors."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys


def read(path):
    return json.loads(path.read_bytes())


def latex(family, edges):
    size=sum(2+x for x in family)
    labels=['']*size
    inv=[]
    trace=[size,size+1] in edges
    for a,b in edges:
        if b<size:
            s=len(inv)+1
            labels[a],labels[b]=f'u_{s}',f'v_{s}'
            inv.append('g^{'+labels[a]+' '+labels[b]+'}')
        elif a<size:
            labels[a]=['i','j'][b-size]
    pieces=[]
    for d in family:
        p,labels=labels[:d+2],labels[d+2:]
        pieces.append('g_{'+p[0]+' '+p[1]+','+' '.join(p[2:])+'}')
    assert not labels
    expr=' '.join(inv+pieces)
    return ('g_{ij} '+expr).strip() if trace else r'\operatorname{Sym}_{ij}\left('+expr+r'\right)'


def main(base,dest):
    dest.mkdir()
    head=['dimension','total_order','family','orbit_id','phase1_name','is_basis_column',
          'conserved_coefficient','sum_convention_latex']
    for d in (4,5):
        with (dest/f'candidates{d}.csv').open('x',newline='',encoding='utf-8-sig') as fp:
            writer=csv.writer(fp)
            writer.writerow(head)
            for order in (0,2,4):
                lifted=read(base/f'lift{d}'/f'order{order}.json')
                cols=lifted['raw_ids']
                coefficients={(tuple(cols[r][0]),cols[r][1]):v for r,j,v in lifted['raw_conserved']}
                for family in ((),(2,),(1,1),(2,2),(2,1,1),(1,1,1,1)):
                    if sum(family)!=order: continue
                    name='D'+''.join(map(str,family)) if family else 'g'
                    pivots=read(base/f'syntax{d}_cert'/(name+'_basis.json'))['pivots']
                    for record in read(base/f'syntax{d}'/(name+'_orbits.json')):
                        i=record['id']
                        c=coefficients.get((family,i),'0') if lifted['final_kernel_shape'][1] else ''
                        writer.writerow([d,order,name,i,record.get('phase1_name',''),int(i in pivots),c,latex(family,record['slot_pairs'])])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
