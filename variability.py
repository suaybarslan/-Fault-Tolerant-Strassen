"""Regenerate numerical sample variability using the original experiment design."""
from experiments import *
import pandas as pd
results=json.loads((O/'enumerators.json').read_text()); bads=np.load(O/'failure_masks.npz')
rng=np.random.default_rng(20261125)
for _ in range(3): rng.permutation(14)
raw=[]
stab=[]; floatres=[]
for name in ['SW','SW-2P','SW-new','Orbit-I','Orbit-II','Orbit-III','Pluto-13']:
    U=SCHEMES[name]; a=G(U); n=len(U); dec=[]
    for s in range(4):
        gam=[]; wg=[]; num=0
        for e in it.combinations(range(n),s):
            mask=((1<<n)-1)^sum(1<<i for i in e)
            if bads[name][mask]: continue
            keep=np.array([i for i in range(n) if mask>>i&1]); D=T@np.linalg.pinv(a[keep].astype(float),rcond=1e-12)
            assert np.max(np.abs(D@a[keep]-T))<1e-8
            g=np.linalg.norm(D,2); wt=np.prod(np.linalg.norm(U[keep],ord=1,axis=2),axis=1); weighted=np.linalg.norm(D*wt,2)
            gam.append(g); wg.append(weighted); num+=1
            if s==results[name]['d']-1: dec.append((keep,D,weighted))
        stab.append([name,s,num,max(gam) if gam else np.nan,max(wg) if wg else np.nan])
    dec.sort(key=lambda x:x[2],reverse=True); chosen=dec[:10]+[dec[i] for i in rng.choice(len(dec),size=min(10,len(dec)),replace=False)]
    for size in [64,256]:
        for dist in ['gaussian','scaled','cancellation']:
            for dtype in [np.float32,np.float64]:
                errs=[]; rr=np.random.default_rng(42+size+['gaussian','scaled','cancellation'].index(dist))
                for trial in range(5):
                    x=rr.normal(size=(size,size)); y=rr.normal(size=(size,size)); h=size//2
                    if dist=='scaled': x*=np.geomspace(1e-3,1e3,size)[None,:]; y*=np.geomspace(1e3,1e-3,size)[:,None]
                    if dist=='cancellation': x[:,h:]=x[:,:h]+1e-4*x[:,h:]; y[h:,:]=-y[:h,:]+1e-4*y[h:,:]
                    x=x.astype(dtype); y=y.astype(dtype); ref=(x.astype(np.longdouble)@y.astype(np.longdouble)).astype(float)
                    xb=x.reshape(2,h,2,h).transpose(0,2,1,3).reshape(4,h,h); yb=y.reshape(2,h,2,h).transpose(0,2,1,3).reshape(4,h,h)
                    Y=np.stack([np.einsum('i,ijk->jk',u.astype(dtype),xb)@np.einsum('i,ijk->jk',v.astype(dtype),yb) for u,v in U])
                    for keep,D,_ in chosen:
                        out=np.einsum('ij,jkl->ikl',D.astype(dtype),Y[keep]).reshape(2,2,h,h).transpose(0,2,1,3).reshape(size,size)
                        errs.append(np.linalg.norm(out.astype(float)-ref)/np.linalg.norm(ref)); raw.append([name,size,dist,np.dtype(dtype).name,trial,len(errs)-1,float(errs[-1])])
                floatres.append([name,size,dist,np.dtype(dtype).name,len(errs),float(np.median(errs)),float(np.quantile(errs,.99)),float(max(errs))])
n=14; t=.7+.5*np.cos((2*np.arange(n)+1)*np.pi/(2*n)); U=np.stack([t[:,None]**np.array([0,1,2,3]),t[:,None]**np.array([1,5,0,4])],axis=1); a=G(U)
# This uses the same minimum-norm decoder and exactly 3 erased workers, not maximum tolerance of EPC.
dec=[]
for e in it.combinations(range(n),3):
 keep=np.array([i for i in range(n) if i not in e]); D=T@np.linalg.pinv(a[keep],rcond=1e-13); wt=np.prod(np.linalg.norm(U[keep],ord=1,axis=2),axis=1); dec.append((keep,D,np.linalg.norm(D*wt,2),np.max(np.abs(D@a[keep]-T))))
dec.sort(key=lambda x:x[2],reverse=True); rng=np.random.default_rng(20261125); chosen=dec[:10]+[dec[i] for i in rng.choice(len(dec),size=10,replace=False)]; outrows=[]
for size in [64,256]:
 for dist in ['gaussian','scaled','cancellation']:
  for dtype in [np.float32,np.float64]:
   errs=[];rr=np.random.default_rng(42+size+['gaussian','scaled','cancellation'].index(dist));h=size//2
   for trial in range(5):
    x=rr.normal(size=(size,size));y=rr.normal(size=(size,size))
    if dist=='scaled':x*=np.geomspace(1e-3,1e3,size)[None,:];y*=np.geomspace(1e3,1e-3,size)[:,None]
    if dist=='cancellation':x[:,h:]=x[:,:h]+1e-4*x[:,h:];y[h:,:]=-y[:h,:]+1e-4*y[h:,:]
    x=x.astype(dtype);y=y.astype(dtype);ref=(x.astype(np.longdouble)@y.astype(np.longdouble)).astype(float)
    xb=x.reshape(2,h,2,h).transpose(0,2,1,3).reshape(4,h,h);yb=y.reshape(2,h,2,h).transpose(0,2,1,3).reshape(4,h,h)
    Y=np.stack([np.einsum('i,ijk->jk',u.astype(dtype),xb)@np.einsum('i,ijk->jk',v.astype(dtype),yb) for u,v in U])
    for keep,D,_,_ in chosen:
     out=np.einsum('ij,jkl->ikl',D.astype(dtype),Y[keep]).reshape(2,2,h,h).transpose(0,2,1,3).reshape(size,size);errs.append(np.linalg.norm(out.astype(float)-ref)/np.linalg.norm(ref)); raw.append(["EPC-14",size,dist,np.dtype(dtype).name,trial,len(errs)-1,float(errs[-1])])
   outrows.append(['EPC-14',size,dist,np.dtype(dtype).name,len(errs),float(np.median(errs)),float(np.quantile(errs,.99)),float(max(errs))])

raw=pd.DataFrame(raw,columns=['scheme','size','distribution','dtype','trial','sample','error']); raw.to_csv(O/'floating_samples.csv',index=False)
summary=[]
for key,g in raw.groupby(['scheme','size','distribution','dtype'],sort=False):
    e=g.error.to_numpy(); assert np.all(e>0); z=np.log10(e); summary.append([*key,len(e),e.mean(),e.std(ddof=1),np.median(e),np.quantile(e,.99),max(e),10**z.mean(),z.std(ddof=1),np.quantile(e,.1),np.quantile(e,.9)])
fl=pd.DataFrame(summary,columns=['scheme','size','distribution','dtype','samples','mean','std','median','p99','max','geomean','log10_std','p10','p90']); fl.to_csv(O/'floating_variability.csv',index=False)
old=pd.concat([pd.read_csv(O/'floating.csv'),pd.read_csv(O/'epc_floating.csv')]); ck=old.merge(fl,on=['scheme','size','distribution','dtype'],suffixes=('_old','_new')); assert len(ck)==len(old)==len(fl)
for k in ['median','p99','max']: np.testing.assert_allclose(ck[k+'_old'],ck[k+'_new'],rtol=1e-6,atol=1e-14)
print('Original floating summaries reproduced',flush=True)
