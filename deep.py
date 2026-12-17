from experiments import *
from collections import Counter
from scipy.linalg import null_space
from scipy.optimize import minimize
I=np.eye(2,dtype=int); E=np.eye(4).reshape(4,2,2)
def trans(P,Q,R):
 X=np.array([P@e@np.linalg.inv(Q) for e in E]).reshape(4,4); Y=np.array([Q@e@np.linalg.inv(R) for e in E]).reshape(4,4)
 return np.stack([S[:,0]@X.T,S[:,1]@Y.T],axis=1)
def jfloat(P,Q,R): return np.concatenate([S,trans(P,Q,R)])
patterns={k:np.array(list(it.combinations(range(14),k))) for k in range(2,7)}
keeps={k:np.array([sorted(set(range(14))-set(e)) for e in v]) for k,v in patterns.items()}
D0=np.hstack([DS,np.zeros((4,7))])
def profile(U,maxk=5):
 a=G(U).astype(float); w=np.linalg.norm(a,axis=1); a/=w[:,None]; D=D0*w
 H=null_space(a.T,rcond=1e-9).T; r=14-len(H); counts=[]
 for k in range(2,maxk+1):
  e=patterns[k]; h=H[:,e].transpose(1,0,2); d=D[:,e].transpose(1,0,2)
  x=np.linalg.matrix_rank(h,tol=1e-8); y=np.linalg.matrix_rank(np.concatenate([h,d],axis=1),tol=1e-8); counts.append(int(np.sum(x!=y)))
  if counts[-1]: break
 return r, next((k+2 for k,c in enumerate(counts) if c),maxk+1),counts[-1]
def scan():
 M=[np.array(x).reshape(2,2) for x in it.product(range(-3,4),repeat=4) if abs(x[0]*x[3]-x[1]*x[2])==1]
 rng=np.random.default_rng(39107); hist=Counter(); best={}; deficient=[]
 for mode,n in [('original',1000),('triple',6000),('near',6000)]:
  for k in range(n):
   P,R=M[rng.integers(len(M))],M[rng.integers(len(M))]; Q=I if mode=='original' else M[rng.integers(len(M))]
   if mode=='near':
    typ=k%4
    if typ==0: P=I
    if typ==1: Q=I
    if typ==2: R=I
    if typ==3: P=I; Q=I
   # use integer inverse directly (unimodular)
   qi=np.array([[Q[1,1],-Q[0,1]],[-Q[1,0],Q[0,0]]])*round(np.linalg.det(Q)); ri=np.array([[R[1,1],-R[0,1]],[-R[1,0],R[0,0]]])*round(np.linalg.det(R))
   X=np.array([P@e@qi for e in E.astype(int)]).reshape(4,4); Y=np.array([Q@e@ri for e in E.astype(int)]).reshape(4,4); U=np.concatenate([S,np.stack([S[:,0]@X.T,S[:,1]@Y.T],axis=1)])
   r=np.linalg.matrix_rank(G(U).astype(float),tol=1e-8)
   if r==10: continue
   r,d,c=profile(U); hist[(mode,r,d)]+=1
   if r not in best or (d,-c)>(best[r][0],-best[r][1]):
    best[r]=(d,c,P.tolist(),Q.tolist(),R.tolist()); print('best',r,best[r],flush=True)
   if mode=='original': deficient.append([k,r,d,c,P.tolist(),Q.tolist(),R.tolist()])
  print(mode,hist,flush=True)
 (O/'deficient.json').write_text(json.dumps({'hist':[[*k,v] for k,v in hist.items()],'best':best,'original':deficient},indent=2))
 for r,(d,c,P,Q,R) in best.items():
  a,b,rr,pr,bound=enumerate_exact(joint(P,R,Q)); print('cert',r,rr,a.tolist(),flush=True)
if __name__=='__main__': scan()
