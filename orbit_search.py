"""Seeded exploration of integer basis transformations; shortlisted candidates are certified."""
from experiments import *
from collections import Counter
rng=np.random.default_rng(39107)
M=[np.array(x).reshape(2,2) for x in it.product(range(-3,4),repeat=4) if abs(x[0]*x[3]-x[1]*x[2])==1]
# For rank-10 pairs the output-space intersection test suffices. Batch all mixed patterns.
patterns={}
for a in range(1,4):
 for b in range(1,5-a):
  I=np.array(list(it.combinations(range(7),a))); J=np.array(list(it.combinations(range(7),b)))
  I=np.repeat(I,len(J),axis=0); J=np.tile(J,(len(I)//len(J),1)); patterns[a,b]=(I,J,np.linalg.matrix_rank(DS.T[I].transpose(0,2,1)))
res=[]; best=None
for k in range(1000):
 P,R=M[rng.integers(len(M))],M[rng.integers(len(M))]; U=joint(P,R)
 if np.linalg.matrix_rank(G(U).astype(float))!=10: continue
 D2=np.array([(inv(P)@x.reshape(2,2)@R).ravel() for x in DS.T]).T
 counts=[0]*5
 for (a,b),(I,J,ri) in patterns.items():
  left=DS.T[I].transpose(0,2,1); right=D2.T[J].transpose(0,2,1); rj=np.linalg.matrix_rank(right); rank=np.linalg.matrix_rank(np.concatenate([left,right],axis=2)); counts[a+b]+=int(np.sum(rank<ri+rj))
 d=next((i for i,x in enumerate(counts) if x),5); score=(d,-counts[d] if d<=4 else 0)
 res.append([k,P.ravel().tolist(),R.ravel().tolist(),d,counts[2],counts[3],counts[4],int(np.abs(U).max()),int(np.count_nonzero(U))])
 if best is None or score>best[0]:
  best=(score,P,R); print('best',k,score,P.tolist(),R.tolist(),flush=True)
with (O/'orbit_search.csv').open('w') as f:
 w=csv.writer(f); w.writerow(['trial','P','R','d_est','A2_est','A3_est','A4_est','max_coeff','nonzero']); w.writerows(res)
_,P,R=best; U=joint(P,R); a,b,r,pr,bound=enumerate_exact(U); d=int(np.flatnonzero(a)[0]); print('certified',d,a.tolist(),flush=True)
(O/'orbit_best.json').write_text(json.dumps({'P':P.tolist(),'R':R.tolist(),'rank':r,'counts':a.tolist(),'primes':pr,'bound':bound,'tested_rank10':len(res),'draws':1000,'histogram':dict(Counter(str(row[3]) for row in res))},indent=2))
