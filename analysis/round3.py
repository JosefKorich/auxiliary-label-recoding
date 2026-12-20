"""Round 3: pre-outcome design. CPU, immutable specs, paired splits, resumable.
Standalone PyTorch implementation; not a bitwise continuation of V8.
"""
import argparse, collections, concurrent.futures, dataclasses, hashlib, itertools, json, math, os, pathlib, random, shutil, statistics, time
from dataclasses import dataclass, asdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BATCHES=('frames','dim3','f121','mixers','mechanism','switch')
SNAPS=(0,100,500,1000,2000,5000,10000)

def hashbytes(*xs):
    h=hashlib.sha256()
    for x in xs: h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

def inverse(a,p):
    a=np.array(a,dtype=np.int64)%p;n=len(a); m=np.c_[a,np.eye(n,dtype=np.int64)]
    for j in range(n):
        k=next((i for i in range(j,n) if m[i,j]),None)
        if k is None: raise ValueError('singular')
        m[[j,k]]=m[[k,j]];m[j]=m[j]*pow(int(m[j,j]),-1,p)%p
        for i in range(n):
            if i!=j:m[i]=(m[i]-m[i,j]*m[j])%p
    return m[:,n:]

def algebra(p,kind):
    n=2 if kind=='field2' else 3; T=np.zeros((n,n,n),dtype=np.int64)
    if kind=='upper':
        T[0,0,0]=T[0,1,1]=T[1,2,1]=T[2,2,2]=1
    else:
        r=next(i for i in range(2,p) if pow(i,(p-1)//2,p)==p-1) if n==2 else None
        for i,j in itertools.product(range(n),repeat=2):
            v=np.zeros(2*n-1,dtype=np.int64);v[i+j]=1
            for k in range(2*n-2,n-1,-1):
                if n==2:v[k-2]+=r*v[k]
                else:v[k-3]+=v[k];v[k-2]+=v[k] # x^3=x+1 over F3
            T[i,j]=v[:n]%p
    return T

def transform(T,U,V,p):
    return np.einsum('ia,jb,ijk,ck->abc',U,U,T,inverse(V,p))%p

def scores(T,p):return [int(np.count_nonzero((T[:,:,0]-k*T[:,:,-1])%p)) for k in range(p)]

def frames(p,kind,count):
    """Select on algebraic scores alone; no neural outcomes. Same input frame on both operands."""
    T=algebra(p,kind);n=T.shape[0];rng=np.random.default_rng(727000+p+n+(kind=='upper')*100);out=[];seen=set()
    for _ in range(20000):
        U=rng.integers(0,p,(n,n));V=rng.integers(0,p,(n,n))
        try:inverse(U,p);Q=transform(T,U,V,p)
        except ValueError:continue
        sc=scores(Q,p);k=int(np.argmin(sc));key=tuple(Q.ravel())
        if not k or sc.count(sc[k])!=1 or key in seen:continue
        if not np.any(Q[:,:,-1]):continue
        seen.add(key);out.append((U.tolist(),V.tolist(),k,sc))
        if len(out)==count:return out
    raise RuntimeError('not enough algebraic frames')

@dataclass(frozen=True)
class Job:
    batch:str; p:int; kind:str; frame:int; seed:int; arm:str; ntrain:int=0; model:str='hadamard'; lr:float=.01; wd:float=1.; end:int=2000; reset:bool=False
    def key(self):return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()[:24]

# Freeze presentation catalog independently of all neural outcomes.
CAT={(p,kind):frames(p,kind,2) for p,kind in [(5,'field2'),(7,'field2'),(3,'field3'),(3,'upper')]}

def get_frame(j):
    if j.batch in ('frames','dim3'):
        U,V,k,s=CAT[j.p,j.kind][j.frame]
    else:
        U=[[1,j.frame],[0,1]];V=[[1,0],[0,1]];k=j.frame;s=None
    T=transform(algebra(j.p,j.kind),np.array(U),np.array(V),j.p)
    return T,k,scores(T,j.p)

def jobs(b):
    if b in ('frames','dim3'):
        tasks=[(5,'field2'),(7,'field2')] if b=='frames' else [(3,'field3'),(3,'upper')]
        for p,kind in tasks:
            for f in range(2):
                for s,a in itertools.product(range(21001,21011),[f'C{k}' for k in range(p)]+['S']):yield Job(b,p,kind,f,s,a)
    elif b=='f121':
        for t,n,s,a in itertools.product((1,2),(2000,3000,4000,5000,6000),range(22001,22009),('C0','P','S')):yield Job(b,11,'field2',t,s,a,ntrain=n,end=10000)
    elif b=='mixers':
        for model,lr,wd,s,a in itertools.product(('matched_sum','matched_product','transformer'),(.003,.01),(.3,1.),range(23001,23007),('C0','C1')):yield Job(b,7,'field2',1,s,a,model=model,lr=lr,wd=wd,end=10000)
    elif b=='mechanism':
        for s,a in itertools.product(range(24001,24011),('C0','C1','S')):yield Job(b,7,'field2',1,s,a)
    elif b=='switch':
        for s,source,dest,reset in itertools.product(range(24001,24011),('C0','C1','S'),('C0','C1','S'),(False,True)):
            # Unswitched carry controls already exist in mechanism; include reset controls.
            if source==dest and not reset:continue
            yield Job(b,7,'field2',1,s,source+'-'+dest,reset=reset)
    else:raise ValueError(b)

def dataset(j):
    T,k,sc=get_frame(j);p=j.p;n=T.shape[0];q=p**n
    v=np.array(list(itertools.product(range(p),repeat=n)),dtype=np.int64)
    u=np.repeat(v,q,axis=0);w=np.tile(v,(q,1));x=np.c_[u,w];z=np.einsum('bi,bj,ijk->bk',u,w,T)%p
    arm=j.arm.split('-')[-1];karm=k if arm=='P' else (0 if arm=='S' else int(arm[1:]));y=np.c_[(z[:,0]-karm*z[:,-1])%p,z[:,-1]]
    rng=np.random.default_rng(j.seed);order=rng.permutation(q*q);half=round(q*q/2);tr=order[:j.ntrain or half];te=order[half:]
    novel=~np.isin((te%q)*q+te//q,tr)
    assert len(np.intersect1d(tr,te))==0 and novel.any()
    return torch.from_numpy(x),torch.from_numpy(y),tr,te,novel,dict(predicted=k,sparsity=sc,tensor=T.tolist(),arm_k=karm)

class Net(nn.Module):
    def __init__(self,p,n,model):
        super().__init__();d=64//n;ed=n*d;self.n=n;self.p=p;self.model=model
        if model=='transformer':
            assert n==2;d=26;self.tables=nn.ModuleList([nn.Embedding(p,d) for _ in range(4)]);self.pos=nn.Parameter(torch.randn(1,2,52)*.02);self.block=nn.TransformerEncoderLayer(52,4,208,dropout=0.,batch_first=True,norm_first=True);self.norm=nn.LayerNorm(52);self.head=nn.Linear(52,2*p);return
        self.tables=nn.ModuleList([nn.Embedding(p,d) for _ in range(2*n)])
        for e in self.tables:nn.init.uniform_(e.weight,-1/math.sqrt(p),1/math.sqrt(p))
        self.A=nn.Linear(ed,128,bias=False);self.B=nn.Linear(ed,128,bias=False);self.hidden=nn.Linear(128,128,bias=False);self.head=nn.Linear(128,2*p,bias=False);self.register_buffer('scale',torch.ones(()))
    def raw(self,x):
        a=[t(x[:,i]) for i,t in enumerate(self.tables)];return torch.cat(a[:self.n],1),torch.cat(a[self.n:],1)
    def mixed(self,x):
        a,b=self.raw(x);a,b=self.A(a),self.B(b);return a+b if self.model=='matched_sum' else a*b
    def features(self,x):
        if self.model=='transformer':
            a,b=self.raw(x);return self.norm(self.block(torch.stack((a,b),1)+self.pos).mean(1))
        return self.hidden(self.mixed(x)/self.scale).relu()
    def forward(self,x):return self.head(self.features(x)).reshape(-1,2,self.p)

def setup(j,x,tr):
    torch.manual_seed(j.seed);net=Net(j.p,x.shape[1]//2,j.model)
    if j.model.startswith('matched'):
        with torch.no_grad():net.scale.copy_(net.mixed(x[tr]).square().mean().sqrt().clamp_min(1e-8))
    return net,torch.optim.AdamW(net.parameters(),lr=j.lr,betas=(.9,.99),weight_decay=j.wd)

def batches(n,seed):
    g=torch.Generator().manual_seed(seed)
    while True:
        z=torch.randperm(n,generator=g) if n>1024 else torch.arange(n)
        for i in range(0,n,1024):yield z[i:i+1024]

def atomic(path,obj,torchfile=False):
    tmp=path.with_name(path.name+'.tmp');torch.save(obj,tmp) if torchfile else tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)

def read(path):return torch.load(path,map_location='cpu',weights_only=True)

@torch.no_grad()
def evaluate(net,x,y,tr,te,novel):
    def count(ids):
        h=torch.cat([net(x[z]).argmax(-1)==y[z] for z in np.array_split(ids,max(1,math.ceil(len(ids)/2048)))]);return {'n':len(h),'aux':int(h[:,0].sum()),'target':int(h[:,1].sum()),'joint':int(h.all(1).sum())}
    net.eval();out={'train':count(tr),'test':count(te),'novel':count(te[novel])};net.train();return out


def train(j,root,stop=None):
    torch.set_num_threads(1);torch.set_flush_denormal(True);dest=root/j.batch/j.key();dest.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (dest/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _train(j,root,dest,stop)

def _train(j,root,dest,stop):
    x,y,tr,te,novel,design=dataset(j);net,opt=setup(j,x,tr);arm=j.arm.split('-')[-1]
    ident=dict(job=asdict(j),design=design,code=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__),numpy=np.__version__,train=hashbytes(tr),test=hashbytes(te),novel=hashbytes(te[novel]),target=hashbytes(y[:,1]),inputs=hashbytes(x),init=hashbytes(*[v.detach().numpy() for k,v in net.state_dict().items() if k!='scale']))
    done=dest/'result.json';resume=dest/'resume.pt';start=0;hist=[];elapsed=0.;examples=0
    if done.exists():
        r=json.loads(done.read_text());assert r['identity']==ident and r['history'][-1]['step']==j.end;return r
    if resume.exists():
        r=read(resume);assert r['identity']==ident;net.load_state_dict(r['model']);opt.load_state_dict(r['optimizer']);start=r['step'];hist=r['history'];elapsed=r['seconds'];examples=r['examples']
    elif j.batch=='switch':
        src=dataclasses.replace(j,batch='mechanism',arm=j.arm.split('-')[0],reset=False);parent=root/'mechanism'/src.key()/'1000.pt';r=read(parent)
        assert r['step']==1000 and r['identity']['job']==asdict(src)
        for k in ('train','test','novel','target','inputs','init','code','torch','numpy'):assert ident[k]==r['identity'][k],k
        net.load_state_dict(r['model']);start=1000;examples=r['examples']
        if not j.reset:opt.load_state_dict(r['optimizer'])
        # Prefix scores have different auxiliary labels: keep only new-regime observations.
    stream=batches(len(tr),j.seed)
    for _ in range(start):next(stream)
    began=time.monotonic()
    def state(step):return dict(identity=ident,model=net.state_dict(),optimizer=opt.state_dict(),step=step,history=hist,seconds=elapsed+time.monotonic()-began,examples=examples)
    if j.batch=='mechanism' and not start:atomic(dest/'0.pt',state(0),True)
    for step in range(start+1,j.end+1):
        ix=tr[next(stream).numpy()];out=net(x[ix]);loss=.5*F.cross_entropy(out[:,1],y[ix,1]);loss=loss+(.5*F.cross_entropy(out[:,0],y[ix,0]) if arm!='S' else 0);opt.zero_grad(set_to_none=True);loss.backward();opt.step();examples+=len(ix)
        if step==1 or step%100==0 or step==j.end:hist.append(dict(step=step,**evaluate(net,x,y,tr,te,novel)))
        if j.batch=='mechanism' and step in SNAPS:atomic(dest/f'{step}.pt',state(step),True)
        if step%500==0 or step==stop or step==j.end:atomic(resume,state(step),True)
        if stop==step and step<j.end:return None
    result=dict(identity=ident,history=hist,seconds=elapsed+time.monotonic()-began,examples=examples,parameters=sum(v.numel() for v in net.parameters()));atomic(done,result);resume.unlink(missing_ok=True);return result


def summarize(root):
    rows=[]
    for b in BATCHES:
        for j in jobs(b):
            f=root/b/j.key()/'result.json'
            if f.exists():
                r=json.loads(f.read_text());assert r['identity']['job']==asdict(j);h=r['history'][-1];assert h['step']==j.end
                rows.append(dict(**asdict(j),predicted=r['identity']['design']['predicted'],examples=r['examples'],seconds=r['seconds'],parameters=r['parameters'],**{s:100*h[s]['target']/h[s]['n'] for s in ('train','test','novel')}))
    atomic(root/'endpoints.json',rows);return rows

def manifest(root):
    m=dict(code=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__),numpy=np.__version__,frames={str(k):v for k,v in CAT.items()},counts={b:len(list(jobs(b))) for b in BATCHES})
    m=json.loads(json.dumps(m))  # Normalize tuples for repeat invocations.
    f=root/'manifest.json'
    if f.exists() and json.loads(f.read_text())!=m:raise RuntimeError('manifest drift: use a new root')
    if not f.exists():atomic(f,m)
    return m

def smoke():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        root=pathlib.Path(t)
        for b in ('frames','dim3','f121','mixers','mechanism'):
            j=dataclasses.replace(next(iter(jobs(b))),end=2);train(j,root,stop=1);a=train(j,root);assert a['history'][-1]['step']==2
        j=dataclasses.replace(next(x for x in jobs('mixers') if x.model=='transformer'),end=2);train(j,root)
        # Exact resume vs uninterrupted final parameters on a checkpoint-retaining model.
        j=dataclasses.replace(next(iter(jobs('mechanism'))),end=100);r1=root/'one';r2=root/'two';train(j,r1,stop=1);a=train(j,r1);b=train(j,r2);assert a['history']==b['history']
        for k,v in read(r1/j.batch/j.key()/'100.pt')['model'].items():assert torch.equal(v,read(r2/j.batch/j.key()/'100.pt')['model'][k]),k
        # Test fork mechanics with a cheap 1,001-step parent, on the exact production spec
        # (1000 required for the switch): short smoke separately via --switch-smoke.
    print('SMOKE OK: five batches, transformer, exact checkpoint resume',flush=True)

def worker(j,root):
    if shutil.disk_usage(root).free<2*1024**3:raise RuntimeError('disk reserve below 2 GiB')
    train(j,root);return j.key()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,default=pathlib.Path.home()/'coms4776-round3');p.add_argument('--workers',type=int,default=3);p.add_argument('--batches',nargs='+',choices=BATCHES,default=['mechanism','switch','frames','dim3','f121','mixers']);p.add_argument('--smoke',action='store_true');p.add_argument('--plan',action='store_true');p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.workers<1:p.error('workers must be positive')
    if a.smoke:return smoke()
    if a.plan:print(json.dumps({b:len(list(jobs(b))) for b in a.batches},indent=2));return
    root=a.root.resolve();root.mkdir(parents=True,exist_ok=True);manifest(root)
    if a.summarize:print(len(summarize(root)));return
    import fcntl,multiprocessing
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for b in a.batches:
            if b=='switch' and not all((root/'mechanism'/j.key()/'result.json').exists() for j in jobs('mechanism')):raise RuntimeError('run mechanism first')
            js=list(jobs(b));print('START',b,len(js),flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                futures={pool.submit(worker,j,root):j for j in js}
                for i,f in enumerate(concurrent.futures.as_completed(futures),1):print(b,i,len(js),f.result(),flush=True)
            summarize(root)
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
