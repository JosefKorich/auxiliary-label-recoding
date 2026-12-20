"""Exploratory V13 comparisons from archived data. No training."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

d=pd.read_csv('endpoints.csv')
out=Path('tex/figures')
out.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.edgecolor':'#91a0a8','text.color':'#152b40','axes.labelcolor':'#152b40','xtick.color':'#35495a','ytick.color':'#35495a','xtick.major.size':2,'ytick.major.size':2})
teal,orange,blue='#00776e','#b74c1f','#40588b'
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.045)
    plt.close(fig)
def points(ax,y,v,color):
    v=np.array(v)
    ax.scatter(v,y+np.linspace(-.18,.18,len(v)),s=12,facecolor=color,alpha=.59,lw=0)
    ax.scatter(np.median(v),y,marker='D',s=32,facecolor=color,edgecolor='white',lw=.7,zorder=3)
def zero(ax):
    ax.axvline(0,lw=.8,color='#637681',ls='--')
    ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
def legend(colors,names):
    return [Line2D([],[],color=c,marker='o',ls='',ms=5,label=n) for c,n in zip(colors,names)]
# Reconstruct algebraic term counts. V8 uses the smallest nonsquare for x^2.
scores={}
for f in Path('hand/reproduction/coms4776-round3/frames').glob('*/result.json'):
    i=json.loads(f.read_text())['identity'];j=i['job'];p=j['p']
    T=np.array(i['design']['tensor'])
    sc=[np.count_nonzero((T[:,:,0]-k*T[:,:,1])%p) for k in range(p)]
    assert i['design']['sparsity']==sc
    scores[p,j['frame']]=sc
assert len(scores)==4
rows=[]
for (batch,p,t),g in d[d.batch.isin(['E01','frames'])].groupby(['batch','p','t']):
    p,t=int(p),int(t)
    if batch=='E01':
        r=next(i for i in range(2,p) if pow(i,(p-1)//2,p)==p-1)
        sc=[1+2*(k!=t)+int((r+t*t-2*t*k)%p!=0) for k in range(p)]
    else:sc=scores[p,t]
    label=f'{p*p}  '+(f't={t}' if batch=='E01' else f'frame {t+1}')
    assert sc.count(2)==1 and (g.predicted==sc.index(2)).all()
    assert len(g)==10*(p+1)
    for metric in ['test','novel']:
        x=g.pivot(index='seed',columns='arm',values=metric)
        assert not x.isna().any().any()
        by={h:[f'C{k}' for k,n in enumerate(sc) if n==h] for h in (2,3,4)}
        if not by[3]:
            assert (p,t,batch)==(5,1,'frames') and (x==100).all().all()
            continue
        m={h:x[arms].median(axis=1) for h,arms in by.items()}
        for seed in x.index:
            rows.append(dict(setting=label,split=metric,seed=seed,support=' '.join(map(str,sc)),
                mean34=x[by[3]].loc[seed].mean()-x[by[4]].loc[seed].mean(),two=m[2][seed],three=m[3][seed],four=m[4][seed],
                two_three=m[2][seed]-m[3][seed],three_four=m[3][seed]-m[4][seed]))
r=pd.DataFrame(rows)
assert len(r)==140
r.to_csv('support_by_seed.csv',index=False)
print(r.groupby(['split','setting'])[['two_three','three_four']].median().round(3))
print(r.groupby(['split','setting'])[['two_three','three_four']].agg(lambda x:(x>0).sum()))
fig,axs=plt.subplots(1,2,figsize=(6.4,2.35),layout='constrained',sharey=True)
for ax,col,title,c in zip(axs,['two_three','three_four'],['Two terms minus three','Three terms minus four'],[teal,blue]):
    zero(ax)
    for i,name in enumerate(r.setting.unique()):
        g=r[(r.setting==name)&(r.split=='test')].sort_values('seed')
        points(ax,i,g[col],c)
    ax.set(yticks=range(7),yticklabels=r.setting.unique(),ylim=(6.6,-.6),title=title,xlabel='Target gain (pp)',xlim=(-5,82) if col=="two_three" else (-56,11),xticks=[0,20,40,60,80] if col=="two_three" else [-50,-30,-10,0])
    ax.axhline(3.5,color='#d0d8de',lw=.6)
axs[0].tick_params(axis='y',length=0)
save(fig,'support')
# Architecture trajectories and per-seed time averages.
v=pd.read_csv('dynamics.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(6.45,2.05),layout='constrained',gridspec_kw={'width_ratios':[1.2,1]})
zero(b)
a.axhline(0,color='#708090',lw=.7)
for row,(batch,model,c,code) in enumerate([('B01','hadamard',teal,'-'),('B11','mlp',orange,'--'),('B11','transformer',blue,':')]):
    data=[]
    for f in Path('raw').glob(f'*/{batch}/*/result.json'):
        u=json.loads(f.read_text());j=u['identity']['job']
        if j['model']!=model or j['arm'] not in ('C0','C1'):continue
        for h in u['history']:data.append([j['seed'],j['arm'],h['step'],100*h['test']['second']/h['test']['n']])
    x=pd.DataFrame(data,columns=['seed','arm','step','score']).pivot(index='step',columns=['arm','seed'],values='score')
    z=x.C1-x.C0
    assert z.shape==(57,10) and not z.isna().any().any()
    means=np.trapezoid(z.to_numpy(),z.index.to_numpy(),axis=0)/19999
    assert np.allclose(means,v.loc[v.effect==f'{batch} {model} test 1-20000',list(map(str,z.columns))].to_numpy()[0])
    a.plot(z.index/1000,z.median(axis=1),code,lw=1.65,color=c)
    points(b,row,means,c)
a.set(xlabel='Updates (thousands)',ylabel='C1 − C0 (pp)',title='Median paired gain',xlim=(0,20),xticks=[0,5,10,15,20])
b.set(yticks=range(3),yticklabels=['Hadamard','Additive','Transformer'],ylim=(2.5,-.5),xlabel='Average gain (pp)',title='Time averages',xticks=[0,10,20,30])
for tick,c in zip(b.get_yticklabels(),[teal,orange,blue]):tick.set_color(c)
save(fig,'architectures')
# Fixed test rows by seed in the nested size study.
fig,axs=plt.subplots(1,2,figsize=(6.4,2.05),sharey=True,layout='constrained')
for ax,t in zip(axs,[1,2]):
    g=d[(d.batch=='f121')&(d.t==t)]
    assert g.groupby('seed').split_test.nunique().max()==1
    x=g.pivot(index='ntrain',columns=['arm','seed'],values='test')
    z=x.P-x.C0
    assert z.shape==(5,8) and not z.isna().any().any()
    ax.axhline(0,color='#607789',lw=.7,ls='--')
    ax.plot(z.index/1000,z,color='#8396ac',alpha=.65,marker='o',ms=2.8,lw=.85)
    ax.plot(z.index/1000,z.median(axis=1),color=teal,lw=2,marker='D',ms=4)
    ax.set(xticks=[2,3,4,5,6],xlabel='Training pairs (thousands)',title=f'Shear t = {t}',ylim=(-12,101))
    print('6k min, max, 5k-to-6k gains positive:',t,z.loc[6000].min(),z.loc[6000].max(),(z.loc[6000]>z.loc[5000]).sum())
    z.to_csv(f'f121_gain_t{t}.csv')
axs[0].set_ylabel('Predicted − C0 (pp)')
save(fig,'nested')
print('Mean sensitivity check',r.groupby(['split','setting']).mean34.median())
assert (r[r.split=='test'].groupby('setting').three_four.median()<0).all()
# Diagram of the two forward paths and the gradient intervention.
from matplotlib.patches import FancyBboxPatch
fig,a=plt.subplots(figsize=(6.55,1.56))
a.set(xlim=(0,100),ylim=(0,26));a.axis('off')
ink='#182f48'
def box(x,y,w,h,head,sub,c,fill):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.1,rounding_size=1.4',facecolor=fill,edgecolor=c,lw=.85))
    a.text(x+w/2,y+h*.69,head,ha='center',va='center',fontsize=9.3,color=c,weight='bold')
    a.text(x+w/2,y+h*.28,sub,ha='center',va='center',fontsize=9.2,color=ink)
def arrow(x,y,u,v,color=ink,ls='-'):
    a.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',mutation_scale=10,lw=1.05,ls=ls,color=color,shrinkA=0,shrinkB=0))
box(.5,8,16,10,'Inputs',r'$(u,v)$',ink,'#f4f7fa')
box(23,8,23,10,'Shared trunk',r'$h_\theta(u,v)$',blue,'#edf1f9')
box(64,15,35,10,'Fixed target',r'$z_T$',teal,'#eaf7f4')
box(64,1,35,10,'Auxiliary label',r'$z_0$ or $z_0-kz_T$',orange,'#fdf3eb')
arrow(16.6,13,22.6,13);arrow(46.2,16,63.5,20);arrow(46.2,11,63.5,8)
arrow(63.5,4,46.4,8.2,orange,'--')
a.text(49,1.4,r'$g=0$ blocks flow',ha='center',color=orange,fontsize=8.5)
a.text(32.5,23,r'Choose $k$ from the multiplication law',ha='center',color=ink,fontsize=8.5)
save(fig,'overview')
# Marginal confidence intervals use the same order-statistic construction as the paper.
data=pd.read_csv('effects.csv')
tests=data[data.metric=='test']
labels=['B01 2000 C1-C0','C1-D1','B03 solo','B04 2000 C1-C0','E04 100000 C1-C0']
labels+=sorted(x for x in tests.label if x.startswith('f121') and '6000' in x and not x.endswith('solo'))
assert len(labels)==7
names=['C1 − C0  (= interaction)','C1 − blocked C1','C1 − solo, fresh seeds','C1 − C0, grouped','C1 − C0, 100k','121, t=1   predicted − C0','121, t=2   predicted − C0']
fig,ax=plt.subplots(figsize=(6.35,2.3),layout='constrained')
zero(ax)
forest=[]
for i,label in enumerate(labels):
    row=tests[tests.label==label].iloc[0]
    vv=sorted(json.loads(row.paired).values())
    assert len(vv)==(8 if i>=5 else 10)
    lo,hi=(vv[0],vv[-1]) if i>=5 else (vv[1],vv[-2])
    c=[teal]*5+[blue]*2
    med=row['median']
    ax.errorbar(med,i,xerr=[[med-lo],[hi-med]],fmt='D',color=c[i],lw=1.4,capsize=3,ms=5)
    ax.text(104,i,f'{med:+.2f}',ha='right',va='center',color=c[i],fontsize=8.6)
    forest.append([label,len(vv),lo,med,hi])
ax.axhline(4.5,lw=.7,color='#c8d3da')
ax.set(yticks=range(7),yticklabels=names,ylim=(6.6,-.6),xlim=(-8,106),xticks=range(0,81,20),xlabel='Paired target gain (pp)')
ax.tick_params(axis='y',length=0)
save(fig,'forest')
pd.DataFrame(forest,columns=['contrast','seeds','lower','median','upper']).to_csv('forest.csv',index=False)
# Sustained crossings and dose observations, distinct experiments.
fig,(a,b)=plt.subplots(1,2,figsize=(6.5,2.18),layout='constrained')
cross=[]
for arm,c in [('C1',teal),('C0',orange),('S',blue)]:
    times=[]
    for f in sorted(Path('raw').glob('*/E04/*/result.json')):
        u=json.loads(f.read_text());j=u['identity']['job']
        if j['arm']!=arm:continue
        h=u['history']
        hits=[z['test']['second']>=.95*z['test']['n'] for z in h]
        first=next((h[i]['step'] for i in range(len(h)-2) if all(hits[i:i+3])),np.inf)
        times.append(first);cross.append([arm,j['seed'],first])
    assert len(times)==10
    t=np.unique([0]+[x for x in times if x!=np.inf]+[100000])
    a.step(t/1000,[sum(x<=v for x in times) for v in t],where='post',color=c,label=arm,lw=1.65)
a.set(xlim=(0,100),ylim=(-.5,10.5),xticks=[0,25,50,75,100],xlabel='Updates (thousands)',ylabel='Seeds reaching criterion',title='Three checks at 95% or above')
a.legend(loc='center right',frameon=False,fontsize=8)
pd.DataFrame(cross,columns=['arm','seed','first']).to_csv('sustained.csv',index=False)
doses=[('B02','D1'),('B06','G0.25'),('B06','G0.5'),('B01','C1'),('B06','G2'),('E03','G4'),('E03','G8')]
q=[]
for batch,arm in doses:
    vals={}
    for f in Path('raw').glob(f'*/{batch}/*/result.json'):
        u=json.loads(f.read_text());j=u['identity']['job']
        if j['arm']==arm:
            h=next(z['test'] for z in u['history'] if z['step']==2000)
            vals[j['seed']]=100*h['second']/h['n']
    assert sorted(vals)==list(range(4001,4011))
    q.append([vals[k] for k in sorted(vals)])
q=np.array(q)
assert q.shape==(7,10) and np.allclose(np.median(q,1),[26.69,43.17,48.29,57.87,71.44,92.92,94.13],atol=.005)
b.plot(q,color='#98a7b5',alpha=.48,lw=.8)
b.plot(np.median(q,1),color=teal,marker='D',lw=1.7,ms=4)
b.set(xticks=range(7),xticklabels=['0','.25','.5','1','2','4','8'],ylim=(0,105),ylabel='Target test accuracy (%)',xlabel='Shared gradient multiplier',title='Recoded auxiliary at 2k')
pd.DataFrame(q,index=[0,.25,.5,1,2,4,8],columns=range(4001,4011)).to_csv('doses.csv')
save(fig,'speed_scale')
