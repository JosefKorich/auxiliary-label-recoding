"""Re-evaluate saved model states, not retraining or optimizer replay."""
import argparse, pathlib,sys,json,torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'source'))
import round3 as r
p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);a=p.parse_args();root=a.root
torch.set_num_threads(1);torch.set_flush_denormal(True)
counts=[]
for j in r.jobs('mechanism'):
 x,y,tr,te,novel,design=r.dataset(j);net,_=r.setup(j,x,tr);res=json.loads((root/j.batch/j.key()/'result.json').read_text())
 for k,expected in {'train':tr,'test':te,'novel':te[novel],'target':y[:,1],'inputs':x}.items():assert r.hashbytes(expected)==res['identity'][k]
 for step in (0,100,500,1000,2000):
  st=r.read(root/j.batch/j.key()/f'{step}.pt');assert st['identity']==res['identity'] and st['step']==step;net.load_state_dict(st['model']);assert all(torch.isfinite(v).all() for v in net.state_dict().values())
  if step:
   obs=r.evaluate(net,x,y,tr,te,novel);h=next(h for h in res['history'] if h['step']==step);ok=obs=={k:h[k] for k in obs};counts.append(ok)
   if not ok:print('MISMATCH',j.seed,j.arm,step)
print('checkpoint forward replay',sum(counts),'/',len(counts));assert all(counts) and len(counts)==120
