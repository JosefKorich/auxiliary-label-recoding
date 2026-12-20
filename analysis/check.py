"""Run in verifier extraction directory. See README. No project imports."""
from pathlib import Path
import json,glob,numpy as np,pandas as pd,hashlib,math
from collections import Counter
out=Path(__file__).resolve().parent
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
rows=[]; curves=[]; starts=[]; issues=Counter()
for file in glob.glob('raw/*/*/*/result.json')+glob.glob('hand/reproduction/com*/*/*/result.json'):
 d=json.load(open(file));i=d['identity'];j=i['job'].copy();b=j['batch'];new='frame' in j;p=j['p'];s=j['seed'];q=p**(3 if b=='dim3' else 2);n=q*q
 if new:
  z=i['design'];M=np.array(z['tensor']);sc=[np.count_nonzero((M[:,:,0]-k*M[:,:,-1])%p) for k in range(p)]
  assert sc==z['sparsity'] and sc.index(min(sc))==z['predicted'] and sc.count(min(sc))==1
  assert i['code']==hashlib.sha256(Path('hand/reproduction/source/round3.py').read_bytes()).hexdigest()
  j['t']=j.pop('frame');j['predicted']=z['predicted']
 else:j['predicted']=j['t']
 rng=np.random.default_rng(s)
 if b=='B04':
  x,y=np.triu_indices(q,1);u=rng.permutation(len(x))[:588];tr=np.sort(np.r_[rng.permutation(q)[:24]*(q+1),x[u]*q+y[u],y[u]*q+x[u]]);te=np.setdiff1d(np.arange(n),tr)
 else:
  perm=rng.permutation(n);half=round(n/2);tr=perm[:j.get('ntrain') or half];te=perm[half:]
  if not new:tr=np.sort(tr);te=np.sort(te)
 if b=="E02":tr=np.sort(perm[:1200])
 if digest(tr)!=i['train'] or digest(te)!=i['test']:issues[b]+=1
 else:
  nv=te[~np.isin(te//q+q*(te%q),tr)]
  assert len(nv)==d['history'][-1]['novel']['n'] and (not new or i['novel']==digest(nv))
  if b=='B04':assert np.array_equal(nv,te)
 h=d['history'];assert h[-1]['step']==j['end']
 j.update(params=d['parameters'],record_examples=d['examples'],**{k:i[k] for k in ['init','inputs','train','test','target']})
 j['split_train']=j.pop('train');j['split_test']=j.pop('test')
 if b=='E04':starts.append((j['arm'],s,next((a['step'] for a in h if a['test']['second']>=.95*a['test']['n']),np.nan)))
 for a in h:
  vals={k:100*a[k]['target' if new else 'second']/a[k]['n'] for k in ['train','test','novel']}
  if b in ('B01','B02','B03','B04','E04','mechanism','B11','B16'):
   curves.append(dict(batch=b,arm=j['arm'],seed=s,step=a['step'],model=j['model'],**vals))
  if a==h[-1] or (b in ['B01','E04'] and a['step'] in [2000,3000,5000,10000,20000,50000]):rows.append(dict(**j,step=a["step"],**vals))
assert not issues,issues
df=pd.DataFrame(rows).fillna(dict(kind='field2',ntrain=0,reset=False,lr=.01,wd=1.))
end=df.query('step==end');assert len(end)==1947
keys=['batch','p','kind','t','ntrain','model','lr','wd','seed']
assert not end.duplicated(keys+['arm','reset']).any()
assert end.groupby(keys)[['inputs','target','init','split_train','split_test']].nunique().max().max()==1
end.to_csv(out/'endpoints.csv',index=False)
pd.DataFrame(curves).groupby(['batch','model','arm','step'])[['train','test','novel']].median().to_csv(out/'curves.csv')
print('first95',pd.DataFrame(starts).groupby(0)[2].agg(['count','median']))
plot=pd.read_csv('tex/figure_seed_data.csv').rename(columns={'frame':'t'})
cols=list(plot.columns);idx=cols[:-3]
pd.testing.assert_frame_equal(plot.sort_values(idx).reset_index(drop=True),end[end.batch.isin(plot.batch)][cols].sort_values(idx).reset_index(drop=True),check_dtype=False)
for r in pd.read_csv('tex/f121_summary.csv').itertuples():
 a=end.query('batch=="f121" and ntrain==@r.train_n and t==@r.shear and arm==@r.arm')
 assert np.allclose(a.test.quantile([.5,.1,.9]),[r.median,r.q10,r.q90],atol=1e-10,rtol=0)
results=[]
def effect(label,x,fam='',metric='test'):
 assert x.notna().all();w=int((x>1e-10).sum());l=int((x< -1e-10).sum());n=w+l
 prob=min(1,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)
 results.append(dict(label=label,metric=metric,family=fam,n=len(x),wins=w,ties=len(x)-n,median=x.median(),low=x.min(),high=x.max(),raw=prob,paired=json.dumps(x.round(5).to_dict())))
def v(b,a,step=2000,m='test',reset=False):
 return df.query('batch==@b and arm==@a and step==@step and reset==@reset').set_index('seed')[m]
for m in ['test','novel']:
 for b in ['E01','frames','dim3','f121','mixers','B11','E02','E02F','mechanism']:
  for key,g in end[end.batch==b].groupby(keys[1:-1]):
   x=g.pivot(index='seed',columns='arm',values=m);a='P' if b=='f121' else 'C'+str(g.predicted.iloc[0]);lab=b+str(tuple(map(str,key)))
   effect(lab,x[a]-x.C0,b if m=='test' and b in ('E01','frames','dim3','f121','mixers') else '',m)
   if 'S' in x:effect(lab+' solo',x[a]-x.S,'',m)
   if b in ('E01','frames','dim3'):effect(lab+' best',x[a]-x.drop(columns=[a,'S']).max(axis=1),'',m)
 for k in '01':effect('C'+k+'-D'+k,v('B01','C'+k,m=m)-v('B02','D'+k,m=m),'B02' if m=='test' else '',m)
 for a in ('C0','C1','S'):
  for dest in ('C0','C1','S'):
   if a==dest:continue
   arm=a+'-'+dest
   effect(arm+' carry-reset',v('switch',arm,m=m)-v('switch',arm,m=m,reset=True),'switch' if m=='test' else '',m)
   if a=='C1':
    for r in [True,False]:
     ref=v('switch',dest+'-'+dest,m=m,reset=True) if r else v('mechanism',dest,m=m)
     effect(arm+' prefix reset='+str(r),v('switch',arm,m=m,reset=r)-ref,'',m)
for a,z in [('C0-C1','C0'),('C1-S','S'),('C1-S','C1')]:effect(a+' vs '+z,v('B05',a)-v('B01',z))
effect('B03 interaction',v('B03','C1')-v('B03','C0')-(v('B03','R1')-v('B03','R0')),'B03')
effect('B03 solo',v('B03','C1')-v('B03','S'),'B03')
for b in ['B03','B04','B01','E04']:
 for step in sorted(df[df.batch==b].step.unique()):
  for ref in ('C0','S'):
   effect(f'{b} {step} C1-{ref}',v(b,'C1',step)-v(b,ref,step))
   if ref=='S':effect(f'{b} {step} C0-S',v(b,'C0',step)-v(b,'S',step))
for k,g in end[end.batch=='mixers'].groupby(['lr','wd']):
 x=g.pivot(index='seed',columns=['model','arm'],values='test');effect('interaction '+str(k),x['matched_product'].C1-x['matched_product'].C0-x['matched_sum'].C1+x['matched_sum'].C0)
for m in ['test','unseen']:
 l=[]
 for f in glob.glob('runs/*.json'):
  j=json.load(open(f));n,_,h=j['history'][-1][m];l.append([j['seed'],j['lr'],j['mixer'],j['k'],100*h/n])
 for k,g in pd.DataFrame(l).groupby(1):
  x=g.pivot(index=0,columns=[2,3],values=4);effect('48 mixer '+str(k),x['product'][1]-x['product'][0]-x['sum'][1]+x['sum'][0],'',m)
r=pd.DataFrame(results)
for k,g in r[r.family!=''].groupby('family'):
 a=g.raw.sort_values();r.loc[a.index,'holm']=np.minimum(1,(a*np.arange(len(a),0,-1)).cummax())
r.to_csv(out/'effects.csv',index=False)
df.groupby(keys[:-1]+['arm','step','reset'])[['train','test','novel','record_examples','params']].median().to_csv(out/'cells.csv')
grid=[]
for f in glob.glob('v8/code/results/resilience_main/*.jsonl'):
 for line in open(f):
  d=json.loads(line);c=d['config']
  if c['input_encoding']==c['output_encoding']=='coord':
   grid.append([c['algebra'],c['r_train'],c['aggregation'],any(t<=20000 and a>=.99 for t,a in zip(d['curve']['step'],d['curve']['test_acc'])),str(c['P']),c['seed'],c['data_seed']])
g=pd.DataFrame(grid);print(len(g),g.duplicated([0,1,2,4,5,6]).sum());print(g.groupby([0,1,2])[3].sum().unstack([1,2]));g.groupby([0,1,2])[3].agg(['sum','size']).to_csv(out/'grid.csv')
for key,g in end[end.batch.isin(['B08','B09'])].groupby(['p','t']):
 x=g.pivot(index='seed',columns='arm',values='test');t=key[1];effect('first '+str(tuple(map(int,key))),x['C'+str(t)]-x['C0' if t else 'C1'],'seven')
g=pd.DataFrame(results[-7:]);a=g.raw.sort_values();g.loc[a.index,'holm']=np.minimum(1,(a*np.arange(7,0,-1)).cummax());g.to_csv(out/'seven.csv',index=False);print(g[['label','wins','ties','median','holm']])
for f in glob.glob('v8/code/study/auxiliary_runs/*.json'):
 d=json.load(open(f));c={j['k']:j['history'][-1]['target_hits'] for j in d['conditions']};print(d['seed'],100*(c[1]-c[0])/d['n_test'])
print(Counter((d['config']['model'],d['config']['k'],d['history'][-1]['test']['second']) for d in (json.load(open(f)) for f in glob.glob('v8/code/dec14/output*/direct_sum*/*/result.json'))))
print('ceiling range',end.query('batch=="frames" and p==5 and t==1').test.min())
for k,g in end.query('batch=="f121" and ntrain==6000 and arm=="P"').groupby('t'):print(k,g.test.min(),g.test.max())
for k,g in end[end.batch.isin(['B03','B04','B02','B01','B11','B16','E00','E04'])].groupby(['batch','model']):print(k,len(g))
import matplotlib.pyplot as plt
c=pd.read_csv(out/'curves.csv');fig,ax=plt.subplots(1,3,figsize=(10.7,3.1),layout='constrained')
for i,(field,title) in enumerate([('train','Training'),('test','Ordered test'),('novel','Neither order in training')]):
 for name,color in zip(['C1','C0','S','R1','R0'],['#00746c','#bb4925','#37485e','#8355a5','#ab8426']):
  a=c[(c.batch=='B03')&(c.arm==name)]
  ax[i].plot(a.step,a[field],label=name,color=color,ls='--' if name.startswith('R') else '-',lw=1.7)
 ax[i].set(title=title,xlabel='Updates',ylim=(0,104),xticks=[0,1000,2000]);ax[i].spines[['right','top']].set_visible(False)
ax[0].set_ylabel('Median target accuracy (%)');ax[2].legend(ncol=3,fontsize=8,frameon=False);fig.savefig(out/'controls.pdf')
for k in ['0','1']:
 a=v('B01','C'+k)-v('B02','D'+k)
 print('central 97.85% sign interval',k,sorted(a)[1],sorted(a)[-2])
for k in ('R0','R1'):
 z=[d['history'][-1]['train']['first'] for d in (json.load(open(f)) for f in glob.glob('raw/*/B03/*/result.json')) if d['identity']['job']['arm']==k]
 print('shuffled train',k,np.median(z)/12)
for model in ['mlp','transformer']:
 for k in '01':
  a=[json.load(open(f))['history'][-1]['test']['second'] for f in glob.glob('dec14/output/main/'+model+'-direct_sum-'+k+'-*/result.json')]
  assert len(a)==10
  print('direct product',model,k,np.median(a)/12.01)
for b in ['B02','B01','E00']:
 for f in glob.glob('raw/*/'+b+'/*/result.json'):
  d=json.load(open(f));j=d['identity']['job']
  if j['seed']==4003:print(b,j['arm'], next(a['test']['second'] for a in d['history'] if a['step']==2000))
for f in glob.glob('hand/reproduction/com*/frames/*/result.json'):
 i=json.load(open(f))['identity'];j=i['job'];a=i['design']
 if j['seed']==21001 and j['arm']=='C0':
  t=np.array(a['tensor']);print('predicted matrix',j['p'],j['frame'],((t[:,:,0]-a['predicted']*t[:,:,-1])%j['p']).tolist())
