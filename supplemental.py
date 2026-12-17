"""Model-based latency and hierarchical recursive reliability; requires experiments.py first."""
from experiments import *
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import lognorm
R=json.loads((O/'enumerators.json').read_text()); names=['SW-2P','SW-new','Orbit-I','Orbit-III','Pluto-13','Rep-3','Poly9-14']
# Every distribution has unit mean for the random component; shift is excluded.
surv={'Exponential':lambda t:np.exp(-t), 'Weibull(0.7)':lambda t:np.exp(-(t*math.gamma(1+1/.7))**.7), 'Lognormal(1)':lambda t:lognorm.sf(t,s=1,scale=np.exp(-.5)), 'Pareto(2)':lambda t:min(1.,(.5/t)**2) if t else 1.}
with (O/'latency_models.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['scheme','distribution','mean','p95','p99']);from scipy.optimize import brentq
 for name in names:
  a=R[name]['counts']
  for label,fn in surv.items():
   s=lambda t:float(pf(a,fn(t)))
   w.writerow([name,label,quad(s,0,np.inf,epsabs=1e-9)[0],brentq(lambda t:s(t)-.05,0,1000),brentq(lambda t:s(t)-.01,0,1000)])
plt.rcParams.update({'font.size':9,'figure.figsize':(4,2.8),'axes.grid':True,'grid.alpha':.25,'pdf.fonttype':42})
p=np.geomspace(1e-4,.25,180); S0=R['S']['counts']; H=R['Orbit-III']['counts']
# Nested independent subtree failures. Top protection: apply S reliability twice first.
plt.loglog(p,pf(S0,pf(S0,pf(S0,p))),label='No protection')
plt.loglog(p,pf(H,pf(S0,pf(S0,p))),label='Top protected')
plt.loglog(p,pf(S0,pf(H,pf(S0,p))),label='Middle protected')
plt.loglog(p,pf(S0,pf(S0,pf(H,p))),label='Bottom protected')
plt.xlabel('Leaf erasure probability');plt.ylabel('Root failure probability');plt.legend(fontsize=7);savefig('nested')
# A floating-point EPC example (positive, scaled Chebyshev nodes); rank decisions are not made in float.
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
     out=np.einsum('ij,jkl->ikl',D.astype(dtype),Y[keep]).reshape(2,2,h,h).transpose(0,2,1,3).reshape(size,size);errs.append(np.linalg.norm(out.astype(float)-ref)/np.linalg.norm(ref))
   outrows.append(['EPC-14',size,dist,np.dtype(dtype).name,len(errs),float(np.median(errs)),float(np.quantile(errs,.99)),float(max(errs))])
with (O/'epc_floating.csv').open('w') as f:w=csv.writer(f);w.writerow(['scheme','size','distribution','dtype','samples','median','p99','max']);w.writerows(outrows)
(O/'epc_stability.json').write_text(json.dumps({'nodes':t.tolist(),'s':3,'max_decoder_residual':max(x[3] for x in dec),'max_weighted_gamma':max(x[2] for x in dec),'max_gamma':max(np.linalg.norm(x[1],2) for x in dec)},indent=2))
