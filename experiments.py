import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, sympy as sp, math, itertools as it, csv, json
from pathlib import Path
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent; F=ROOT/'figures'; O=ROOT/'results'; F.mkdir(exist_ok=True); O.mkdir(exist_ok=True)
S=np.array([[[1,0,0,1],[1,0,0,1]],[[0,0,1,1],[1,0,0,0]],[[1,0,0,0],[0,1,0,-1]],[[0,0,0,1],[-1,0,1,0]],[[1,1,0,0],[0,0,0,1]],[[-1,0,1,0],[1,1,0,0]],[[0,1,0,-1],[0,0,1,1]]],dtype=np.int64)
W=np.array([[[1,0,0,0],[1,0,0,0]],[[0,1,0,0],[0,0,1,0]],[[0,0,0,1],[1,-1,-1,1]],[[1,0,-1,0],[0,-1,0,1]],[[0,0,1,1],[-1,1,0,0]],[[1,1,-1,-1],[0,0,0,1]],[[1,0,-1,-1],[1,-1,0,1]]],dtype=np.int64)
P1=np.array([[0,0,1,0],[0,1,0,-1]]); P2=W[1]; PN=np.array([[0,0,1,-1],[0,1,0,-1]])
T=np.zeros((4,16),dtype=np.int64)
for i,j,k in it.product(range(2),repeat=3): T[2*i+j,4*(2*i+k)+2*k+j]=1
DS=np.array([[1,0,0,1,-1,0,1],[0,0,1,0,1,0,0],[0,1,0,1,0,0,0],[1,-1,1,0,0,1,0]])
DW=np.array([[1,1,0,0,0,0,0],[1,0,0,0,1,1,-1],[1,0,-1,1,0,0,-1],[1,0,0,1,1,0,-1]])
def G(U): return np.einsum('ni,nj->nij',U[:,0],U[:,1]).reshape(-1,16)
def inv(P): return np.array(sp.Matrix(P).inv()).astype(np.int64)
def joint(P,R,Q=np.eye(2,dtype=int)):
    P=np.array(P); R=np.array(R); E=np.eye(4,dtype=int).reshape(4,2,2)
    X=np.array([P@e@inv(Q) for e in E]).reshape(4,4); Y=np.array([Q@e@inv(R) for e in E]).reshape(4,4)
    return np.concatenate([S,np.stack([S[:,0]@X.T,S[:,1]@Y.T],axis=1)])
assert np.array_equal(DS@G(S),T) and np.array_equal(DW@G(W),T), (DS@G(S)-T,DW@G(W)-T)
SW=np.concatenate([S,W]); A=joint([[1,1],[-2,-1]],[[1,2],[-1,-1]]); B=joint([[-3,2],[2,-1]],[[-2,-3],[1,2]])
SCHEMES={'S':S,'SW':SW,'SW-P1':np.concatenate([SW,[P1]]),'SW-P2':np.concatenate([SW,[P2]]),'SW-2P':np.concatenate([SW,[P1,P2]]),'SW-new':np.concatenate([SW,[PN,P2]]),'Orbit-I':A,'Orbit-II':B,'Orbit-III':joint([[1,2],[-2,-3]],[[3,1],[-2,-1]])}
# Pluto checksum pairs, Wang and Duursma (2020), Sec. 3.
checks=[]
for (a,b),(c,d) in [((1,2),(-1,1)),((3,-1),(1,2)),((2,-3),(2,1))]:
    checks.extend([[[a,0,b,0],[c,d,0,0]],[[0,a,0,b],[0,0,c,d]]])
    SCHEMES[f'Pluto-{7+len(checks)}']=np.concatenate([S,np.array(checks)])
@njit
def ins(b,row,p):
    v=row.copy()%p
    for k in range(16):
        if v[k]==0: continue
        if b[k,k]!=0: v=(v-v[k]*b[k])%p
        else:
            x=v[k]; a=1; e=p-2
            while e:
                if e%2: a=a*x%p
                x=x*x%p; e//=2
            b[k]=v*a%p; return 1
    return 0
@njit
def walk(a,t,p,i,mask,b,rnk,r,rt):
    if i==len(a):
        r[mask]=rnk; c=b.copy(); q=rnk
        for j in range(len(t)): q+=ins(c,t[j],p)
        rt[mask]=q; return
    walk(a,t,p,i+1,mask,b,rnk,r,rt)
    c=b.copy(); add=ins(c,a[i],p)
    walk(a,t,p,i+1,mask|(1<<i),c,rnk+add,r,rt)
@njit
def allr(a,t,p):
    r=np.zeros(1<<len(a),np.uint8); rt=r.copy()
    walk(a,t,p,0,0,np.zeros((16,16),np.int64),0,r,rt); return r,rt
PRIMES=[int(sp.nextprime(1000000+i*1000)) for i in range(10)]
def enumerate_exact(U):
    a=G(U); n=len(a); rows=np.vstack([a,T]); norms=sorted([max(1,math.isqrt(int(row@row))+1) for row in rows],reverse=True)
    bound=math.prod(norms[:16]); prod=1; r=np.zeros(1<<n,np.uint8); rt=r.copy(); used=[]
    for p in PRIMES:
        x,y=allr(a,T,p); r=np.maximum(r,x); rt=np.maximum(rt,y); prod*=p; used.append(p)
        if prod>bound: break
    assert prod>bound
    bad=(r!=rt); counts=np.bincount([n-i.bit_count() for i in np.flatnonzero(bad).tolist()],minlength=n+1)
    return counts,bad,int(r[-1]),used,bound

def replication(c):
    n=7*c; return np.array([sum((-1)**(j+1)*math.comb(7,j)*math.comb(n-c*j,k-c*j) for j in range(1,min(7,k//c)+1)) for k in range(n+1)])
def pf(a,p):
    p=np.asarray(p); n=len(a)-1; return sum(v*p**k*(1-p)**(n-k) for k,v in enumerate(a) if v)
def lat(a):
    n=len(a)-1; return sum(v/(k*math.comb(n,k)) for k,v in enumerate(a) if k and v)
def savefig(name): plt.tight_layout(); plt.savefig(F/(name+'.pdf'),bbox_inches='tight'); plt.close()
def main():
    results={}; bads={}; counts={}
    for name,U in SCHEMES.items():
        a,b,r,pr,bound=enumerate_exact(U); counts[name]=a; bads[name]=b; d=int(np.flatnonzero(a)[0]); results[name]={'N':len(U),'rank':r,'d':d,'A_d':int(a[d]),'counts':a.tolist(),'primes':pr,'hadamard_bound':bound,'mean_exp':lat(a),'min_fatal':[[j+1 for j in range(len(U)) if not mask>>j&1] for mask in np.flatnonzero(b).tolist() if len(U)-mask.bit_count()==d]}; print(name,r,d,a[d],a.tolist(),flush=True)
    for c in (2,3,4):
        name=f'Rep-{c}'; a=replication(c); counts[name]=a; results[name]={'N':7*c,'rank':7,'d':c,'A_d':7,'counts':a.tolist(),'mean_exp':lat(a)}
    for n in (11,12,14,16):
        a=np.array([math.comb(n,k) if k>n-9 else 0 for k in range(n+1)]); name=f'Poly9-{n}'; counts[name]=a; results[name]={'N':n,'rank':9,'d':n-8,'A_d':int(a[n-8]),'counts':a.tolist(),'mean_exp':lat(a)}
    (O/'enumerators.json').write_text(json.dumps(results,indent=2)); np.savez_compressed(O/'failure_masks.npz',**bads)
    plt.rcParams.update({'font.size':9,'figure.figsize':(4.0,2.8),'axes.grid':True,'grid.alpha':.25,'pdf.fonttype':42})
    selected=['Rep-2','SW','SW-2P','SW-new','Rep-3','Orbit-I','Orbit-III','Pluto-13','Poly9-14']; pp=np.geomspace(.001,.35,150)
    for name in selected: plt.loglog(pp,pf(counts[name],pp),label=name)
    plt.xlabel('Worker erasure probability'); plt.ylabel('Output failure probability'); plt.legend(fontsize=6,ncol=2); savefig('reliability')
    t=np.linspace(.05,5,150)
    for name in selected: plt.semilogy(t,pf(counts[name],np.exp(-t)),label=name)
    plt.xlabel(r'Normalized time $\lambda(t-\tau)$'); plt.ylabel('Completion-time survival'); plt.legend(fontsize=6,ncol=2); savefig('latency')
    rng=np.random.default_rng(20261125); corr=[]
    for name in ('SW','Orbit-I','Orbit-III'):
        b=bads[name]; n=14; m=np.arange(1<<n); p=.02
        for placement in ['paired','contiguous','random']:
            pairs=[(i,i+7) for i in range(7)] if placement=='paired' else ([(2*i,2*i+1) for i in range(7)] if placement=='contiguous' else np.array_split(rng.permutation(n),7))
            for q in [0,.01,.03,.05,.1]:
                probs=np.ones(len(m))
                for i,j in pairs:
                    both=((m>>int(i))&1)+((m>>int(j))&1)
                    probs*=np.where(both==0,q+(1-q)*p*p,np.where(both==1,(1-q)*p*(1-p),(1-q)*(1-p)**2))
                assert abs(probs.sum()-1)<1e-10; corr.append([name,placement,q,float(probs@b)])
    with (O/'correlated.csv').open('w') as f: w=csv.writer(f); w.writerow(['scheme','placement','q','pf']); w.writerows(corr)
    for name in ('SW','Orbit-I','Orbit-III'):
        for pl,ls in [('paired','-'),('contiguous','--')]:
            z=[r for r in corr if r[0]==name and r[1]==pl]; plt.semilogy([r[2] for r in z],[r[3] for r in z],ls,label=f'{name}, {pl}')
    plt.xlabel('Group outage probability'); plt.ylabel('Output failure probability'); plt.legend(fontsize=6); savefig('correlated')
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
                            errs.append(np.linalg.norm(out.astype(float)-ref)/np.linalg.norm(ref))
                    floatres.append([name,size,dist,np.dtype(dtype).name,len(errs),float(np.median(errs)),float(np.quantile(errs,.99)),float(max(errs))])
    for filename,header,data in [('stability.csv',['scheme','erasures','recoverable','gamma','weighted_gamma'],stab),('floating.csv',['scheme','size','distribution','dtype','samples','median','p99','max'],floatres)]:
        with (O/filename).open('w') as f: w=csv.writer(f); w.writerow(header); w.writerows(data)
    for name in ['SW-2P','SW-new','Orbit-I','Orbit-III','Pluto-13']:
        z=[r for r in floatres if r[0]==name and r[1]==256 and r[3]=='float32']; plt.plot([0,1,2],[r[6] for r in z],marker='o',label=name)
    plt.yscale('log'); plt.xticks([0,1,2],['Gaussian','Scaled','Cancellation']); plt.ylabel('99th percentile relative error (FP32)'); plt.legend(fontsize=6); savefig('floating')
    L=np.arange(1,15)
    for h in [0,1,2,3]:
        xx=L[L>=h]; plt.semilogy(xx,2**h*(7/8)**xx,marker='.',label=f'h={h}')
    plt.axhline(1,color='black',lw=.8,ls=':'); plt.xlabel('Recursion depth L'); plt.ylabel('Leaf products / classical'); plt.legend(); savefig('recursion')
if __name__=='__main__': main()
