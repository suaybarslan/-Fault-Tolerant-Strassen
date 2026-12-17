from deep import *
from scipy.linalg import expm
from fractions import Fraction
from time import time
P=np.array([[1,2],[-2,-3]]); R=np.array([[3,1],[-2,-1]]); ks=keeps[3];
def decode(U,weighted=True):
 a=G(U).astype(float); w=np.prod(np.linalg.norm(U,ord=1,axis=2),axis=1); b=a/w[:,None] if weighted else a
 D=T@np.linalg.pinv(b[ks],rcond=1e-10); res=np.max(np.abs(D@b[ks]-T));
 if res>1e-6: return 1e7,None,None
 g=np.linalg.norm(D if weighted else D*w[ks,None,:] if False else D*w[ks][:,None,:],2,axis=(1,2));
 return float(g.max()),D,g
def mat(x): return expm(np.array([[x[0],x[1]],[x[2],-x[0]]]))
def make(x):
 if len(x)==3: return jfloat(P,mat(x),R)
 A,B,C,Q=map(mat,np.reshape(x,(4,3)))
 # common transform applied first then relative transform
 return np.concatenate([trans(A,B,C),trans(P@A,Q@B,R@C)])
def score(x):
 try:
  U=make(x); g,_,_=decode(U); return g
 except (ValueError,np.linalg.LinAlgError,OverflowError): return 1e7
if __name__=='__main__':
 print('baseline ordinary',decode(make(np.zeros(3)),False)[0],'weighted',score(np.zeros(3)),flush=True)
 for n in (3,12):
  x0=np.zeros(n) if n==3 else np.r_[np.zeros(9),best.x]; best=minimize(score,x0,method='Powell',options={'maxiter':20,'maxfev':1800,'xtol':1e-4,'ftol':1e-5}); print(n,best.fun,best.x,best.nfev,flush=True)
  if n==3:
   Q=mat(best.x); print('Q',Q,flush=True); (O/'Qopt.json').write_text(json.dumps({'Q':Q.tolist(),'score':best.fun,'x':best.x.tolist()}))
  else:
   A,B,C,Q=map(mat,best.x.reshape(4,3)); print('global',A,B,C,Q,flush=True); (O/'Globalopt.json').write_text(json.dumps({'A':A.tolist(),'B':B.tolist(),'C':C.tolist(),'Q':Q.tolist(),'score':best.fun,'x':best.x.tolist()}))
