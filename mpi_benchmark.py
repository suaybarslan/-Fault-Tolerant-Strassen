"""Optional MPI benchmark (NOT executed in the supplied study).
Example: mpiexec -n 15 python mpi_benchmark.py --scheme Orbit-III --size 1024 --trials 30
One coordinator plus N physical ranks. All sends drained before the next trial.
"""
from experiments import SCHEMES,G,T
import numpy as np, argparse,time,json
from mpi4py import MPI
p=argparse.ArgumentParser();p.add_argument('--scheme',default='Orbit-III',choices=list(SCHEMES));p.add_argument('--size',type=int,default=1024);p.add_argument('--trials',type=int,default=30);p.add_argument('--straggler-prob',type=float,default=.1);p.add_argument('--delay',type=float,default=.05);p.add_argument('--seed',type=int,default=42);args=p.parse_args();U=SCHEMES[args.scheme];N=len(U);a=G(U); comm=MPI.COMM_WORLD;rank=comm.rank
assert comm.size==N+1 and args.size%2==0
h=args.size//2;rng=np.random.default_rng(args.seed); results=[]
for trial in range(args.trials):
 comm.Barrier()
 if rank==0:
  x=rng.standard_normal((args.size,args.size));y=rng.standard_normal(x.shape); delays=(rng.random(N)<args.straggler_prob)*args.delay
  xb=x.reshape(2,h,2,h).transpose(0,2,1,3).reshape(4,h,h);yb=y.reshape(2,h,2,h).transpose(0,2,1,3).reshape(4,h,h)
  t=MPI.Wtime(); payloads=[(np.einsum('i,ijk->jk',u,xb),np.einsum('i,ijk->jk',v,yb),float(delays[i])) for i,(u,v) in enumerate(U)]; enc=MPI.Wtime()-t
  req=[comm.isend(z,dest=i+1,tag=1) for i,z in enumerate(payloads)]; ids=[];ys=[];finish=None;decode=0.; rec=None
  for _ in range(N):
   st=MPI.Status();z=comm.recv(source=MPI.ANY_SOURCE,tag=2,status=st);ids.append(st.Get_source()-1);ys.append(z)
   if finish is None:
    td=MPI.Wtime();D=T@np.linalg.pinv(a[ids].astype(float));ok=np.max(np.abs(D@a[ids]-T))<1e-8
    if ok:
     rec=np.einsum('ij,jkl->ikl',D,np.array(ys)).reshape(2,2,h,h).transpose(0,2,1,3).reshape(args.size,args.size);finish=MPI.Wtime()-t
    decode+=MPI.Wtime()-td
  MPI.Request.Waitall(req);drain=MPI.Wtime()-t;ref=x@y;err=float(np.linalg.norm(rec-ref)/np.linalg.norm(ref));results.append(dict(trial=trial,encode=enc,decode=decode,first_recovery=finish,drain=drain,error=err))
 else:
  x,y,d=comm.recv(source=0,tag=1);time.sleep(d);comm.send(x@y,dest=0,tag=2)
if rank==0:print(json.dumps(dict(args=vars(args),trials=results),indent=2))
