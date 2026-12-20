"""Post-hoc V12 checks. No fitting or checkpoint selection."""
from pathlib import Path
import numpy as np, pandas as pd, json, math
from itertools import product
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def catalog(p):
    # Dividing both operands by e1 and scaling e2 preserves zero patterns.
    r=next(i for i in range(2,p) if pow(i,(p-1)//2,p)==p-1)
    W=np.array(list(product(range(p),repeat=4))).reshape(-1,2,2)
    W=W[(W[:,0,0]*W[:,1,1]-W[:,0,1]*W[:,1,0])%p!=0]
    D=H=ties=zero=0
    for a in range(p):
        # Columns 1, z, z^2 in reference coordinates, z=a+x
        M=W@np.array([[1,a,a*a+r],[0,1,2*a]])%p
        F=(M[:,0,None,:]-np.arange(p)[None,:,None]*M[:,1,None,:])%p
        assert np.all((F[:,:,0]*F[:,:,2]-F[:,:,1]**2)%p)
        score=(F!=0)@np.array([1,2,1])
        k=score.argmin(1)
        unique=(score==score.min(1,keepdims=True)).sum(1)==1
        keep=unique & (k!=0)
        chosen=F[np.arange(len(k)),k]
        diag=chosen[:,1]==0
        anti=(chosen[:,0]==0)&(chosen[:,2]==0)
        assert np.all((diag|anti)[unique])
        assert np.all(diag[unique]==(M[unique,1,1]!=0))
        D+=int(sum(keep&diag));H+=int(sum(keep&anti))
        ties+=int(sum(~unique));zero+=int(sum(unique&(k==0)))
    assert D==H*(p*p-p+1) and H>0
    assert D+H+ties+zero==p*len(W)
    return dict(p=p,normalized=p*len(W),diagonal=D,antidiagonal=H,ties=ties,unique_zero=zero)
def area(x,y):
    assert np.all(np.diff(x)>0)
    return np.trapezoid(y,x)/(x[-1]-x[0])
def sign(x):
    w=sum(float(z)>1e-10 for z in x);l=sum(float(z)<-1e-10 for z in x)
    return min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
assert area(np.array([1,2,5]),np.array([1,2,5]))==3 and sign([0,1,1,-1])==1 and sign([1]*10)==2/1024
cat=pd.DataFrame([catalog(p) for p in [3,5,7,11]])
print(cat);cat.to_csv('catalog.csv',index=False)
rows=[]
for f in sorted(Path('raw').glob('*/*/*/result.json')):
    d=json.loads(f.read_text());j=d['identity']['job'];b=j['batch']
    if b not in ('B01','B02','B03','B11','E04'):continue
    for h in d['history']:
        rows.append(dict(batch=b,seed=j['seed'],model=j['model'],arm=j['arm'],step=h['step'],
            aux=100*h['test']['first']/h['test']['n'],**{k:100*h[k]['second']/h[k]['n'] for k in ('train','test','novel')}))
df=pd.DataFrame(rows)
stats=[]
def record(label,v):
    v=v.sort_index()
    assert list(v.index)==list(range(4001,4011)) and np.isfinite(v).all()
    lo,hi=sorted(v)[1],sorted(v)[-2]
    stats.append(dict(effect=label,median=v.median(),lo=lo,hi=hi,wins=(v>1e-10).sum(),p_raw=sign(v),**{str(k):x for k,x in v.items()}))
def matrix(b,model='hadamard',metric='test'):
    x=df[(df.batch==b)&(df.model==model)].pivot(index='step',columns=['arm','seed'],values=metric)
    assert not x.isna().any().any()
    return x
for metric in ['test','novel']:
    c=matrix('B01',metric=metric);d=matrix('B02',metric=metric)
    assert (d.D0==d.D1).all().all()
    z=(c.C1.loc[2000]-d.D1.loc[2000])-(c.C0.loc[2000]-d.D0.loc[2000])
    assert np.allclose(z,c.C1.loc[2000]-c.C0.loc[2000])
    record('gate '+metric,z)
    for b,model in [('B01','hadamard'),('B11','mlp'),('B11','transformer'),('E04','hadamard')]:
        m=matrix(b,model,metric)
        for start,end in ([(1,20000),(20000,100000),(50000,100000)] if b=='E04' else [(1,20000)]):
            diff=(m.C1-m.C0).loc[start:end]
            assert (diff.index[0],diff.index[-1])==(start,end)
            record(f'{b} {model} {metric} {start}-{end}',diff.apply(lambda y:area(y.index.to_numpy(),y.to_numpy())))
for model in ['mlp','transformer']:
    x=matrix('B01');y=matrix('B11',model)
    z=x.C1-x.C0-(y.C1-y.C0)
    assert not z.isna().any().any()
    record('average contrast vs '+model,z.apply(lambda a:area(a.index.to_numpy(),a.to_numpy())))
m=matrix('E04')
for thresh in [80,90,95]:
    for streak in [1,3]:
        def crossing(a):
            ok=(a>=thresh).rolling(streak).sum().shift(1-streak)==streak
            return ok.idxmax().where(ok.any())
        a,b=crossing(m.C0),crossing(m.C1)
        print('crossings',thresh,streak,a.count(),b.count(),a.median(),b.median())
        if a.count()==b.count()==10:record(f'time saved {thresh} x{streak}',a-b)
for arm in ['C1','C0']:
    tr=matrix('B01',metric='train')[arm];te=matrix('B01')[arm]
    print(arm,'gap2k', (tr.loc[2000]-te.loc[2000]).median())
record('B01 auxiliary 2k',matrix('B01',metric='aux').C1.loc[2000]-matrix('B01',metric='aux').C0.loc[2000])
r=pd.DataFrame(stats);r.to_csv('dynamics.csv',index=False);print(r.iloc[:,:6].round(4).to_string(index=False))
assert round(r.iloc[0]['median'],2)==30.81
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.5,2.43),layout='constrained')
def panel(a,data,color,label):
    a.plot(data.index/1000,data.median(axis=1),lw=1.4,color=color,label=label)
    a.fill_between(data.index/1000,data.quantile(.1,axis=1),data.quantile(.9,axis=1),color=color,alpha=.13)
for key,col in [('C1','#006d77'),('C0','#b45322'),('S','#536477')]:panel(ax,m[key],col,key)
ax.set(ylabel='Target test accuracy (%)',ylim=(0,104),title='A   Learning curves',xlim=(0,100))
ax.legend(frameon=False,loc='lower right',ncol=3,fontsize=8,columnspacing=.8,handlelength=1.2)
bx.axhline(0,color='#777',lw=.8,ls='--')
panel(bx,m.C1-m.C0,'#5d448d','paired')
bx.set(ylabel='C1 − C0 (pp)',title='B   Paired advantage',xlim=(0,100))
for a in [ax,bx]:
    a.set(xlabel='Updates (thousands)',xticks=[0,20,50,100]);a.grid(axis='y',alpha=.16)
fig.savefig('tex/figures/horizon.pdf')
