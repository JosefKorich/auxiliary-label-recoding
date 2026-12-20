"""Seed-block inference; primary families frozen in PROTOCOL.md."""
import argparse, collections, itertools, json, math, pathlib, statistics
from round3 import BATCHES,jobs,summarize,atomic,manifest

def sign(d):
    n=len(d);pos=sum(x>1e-10 for x in d);neg=sum(x< -1e-10 for x in d);m=pos+neg;z=sorted(d)
    p=min(1.,2*sum(math.comb(m,i) for i in range(min(pos,neg)+1))/2**m) if m else 1.
    return dict(n=n,positive=pos,negative=neg,ties=n-m,median_pp=statistics.median(z),range_pp=[z[0],z[-1]],p=p,seed_deltas=d)

def holm(rs):
    prev=0.
    for i,r in enumerate(sorted(rs,key=lambda v:v['p'])):
        prev=max(prev,min(1.,(len(rs)-i)*r['p']));r['holm']=prev

def analyze(root,allow_partial=False):
    manifest(root);rows=summarize(root);out=[];groups=collections.defaultdict(list)
    for r in rows:groups[(r['batch'],r['p'],r['kind'],r['frame'],r['ntrain'],r['model'],r['lr'],r['wd'])].append(r)
    for key,rr in sorted(groups.items()):
        batch,p,kind,frame,ntrain,model,lr,wd=key
        if batch=='switch':continue
        expected={j.seed for j in jobs(batch) if (j.p,j.kind,j.frame,j.ntrain,j.model,j.lr,j.wd)==key[1:]}
        idx={(r['seed'],r['arm']):r for r in rr};pred=rr[0]['predicted'];a='P' if batch=='f121' else f'C{pred}'
        refs=['C0'] if batch in ('mixers','mechanism') else ['C0','S']
        if batch in ('frames','dim3'):refs.append('BEST')
        for ref in refs:
            arms=[f'C{k}' for k in range(p) if k!=pred] if ref=='BEST' else [ref]
            seeds=[s for s in sorted(expected) if all((s,k) in idx for k in [a]+arms)]
            if not seeds or (set(seeds)!=expected and not allow_partial):continue
            for split in ('test','novel'):
                d=[idx[s,a][split]-max(idx[s,k][split] for k in arms) for s in seeds]
                out.append(dict(batch=batch,group=list(key[1:]),split=split,contrast=f'{a}-{ref}',seeds=seeds,complete=set(seeds)==expected,primary=split=='test' and ref=='C0' and batch in ('frames','dim3','f121','mixers'),**sign(d)))
    # Optimizer carry versus reset within identical source/destination/seed.
    rr=[r for r in rows if r['batch']=='switch'];idx={(r['seed'],r['arm'],r['reset']):r for r in rr};base={(r['seed'],r['arm']):r for r in rows if r['batch']=='mechanism'}
    for a in ('C0','C1','S'):
        for b in ('C0','C1','S'):
            arm=f'{a}-{b}';seeds=[s for s in range(24001,24011) if (s,arm,True) in idx and ((s,arm,False) in idx if a!=b else (s,a) in base)]
            if not seeds or (len(seeds)!=10 and not allow_partial):continue
            for split in ('test','novel'):
                ds=[(idx[s,arm,False] if a!=b else base[s,a])[split]-idx[s,arm,True][split] for s in seeds]
                out.append(dict(batch='switch',group=[a,b],split=split,contrast='carry-reset',seeds=seeds,complete=len(seeds)==10,primary=split=='test' and a!=b,**sign(ds)))
    # Holm only on a complete primary family, never selectively on finished jobs.
    family_sizes={'frames':4,'dim3':4,'f121':10,'mixers':12,'switch':6}
    for b,n in family_sizes.items():
        rs=[r for r in out if r['batch']==b and r['primary']]
        if len(rs)==n and all(r['complete'] for r in rs):holm(rs)
    atomic(root/'contrasts.json',out);return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args();print('contrasts',len(analyze(a.root,a.allow_partial)))
