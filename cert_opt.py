from opt import *
from functools import reduce
from math import gcd

def adj(A): return np.array([[A[1,1],-A[0,1]],[-A[1,0],A[0,0]]],dtype=np.int64)
def inttrans(A,B,C):
 E=np.eye(4,dtype=np.int64).reshape(4,2,2); X=np.array([A@e@adj(B) for e in E]).reshape(4,4); Y=np.array([B@e@adj(C) for e in E]).reshape(4,4); U=np.stack([S[:,0]@X.T,S[:,1]@Y.T],axis=1)
 for u in U:
  for v in u: v//=reduce(gcd,map(int,v))
 return U

def build(A,B,C,Q): return np.concatenate([inttrans(A,B,C),inttrans(P@A,Q@B,R@C)])
if __name__=='__main__':
 A=np.array([[9,-15],[0,10]]); B=np.diag([8,7]); C=np.array([[5,-6],[0,23]]); Q=np.diag([7,9]); U=build(A,B,C,Q); print('initial',decode(U)[0],flush=True)
 rng=np.random.default_rng(1291); best=(decode(U)[0],A,B,C,Q)
 for i in range(700):
  a=np.array([[rng.integers(5,15),-rng.integers(7,24)],[0,rng.integers(5,15)]]); b=np.diag(rng.integers(4,14,size=2)); c=np.array([[rng.integers(3,10),-rng.integers(3,13)],[0,rng.integers(15,40)]]); q=np.diag(rng.integers(4,13,size=2))
  v=decode(build(a,b,c,q))[0]
  if v<best[0]: best=(v,a,b,c,q); print('best',v,a.tolist(),b.tolist(),c.tolist(),q.tolist(),flush=True)
 v,A,B,C,Q=best; U=build(A,B,C,Q); a,b,r,pr,bd=enumerate_exact(U); print('cert',r,a.tolist(),pr,bd,flush=True)
 old=SCHEMES['Orbit-III']; a0,b0,*_=enumerate_exact(old); print('identical masks?',np.array_equal(b,b0),flush=True); assert np.array_equal(b,b0)
 (O/'optimized.json').write_text(json.dumps({'score':v,'A':A.tolist(),'B':B.tolist(),'C':C.tolist(),'Q':Q.tolist(),'U':U.tolist(),'rank':r,'counts':a.tolist(),'primes':pr,'bound':bd},indent=2))
