from cert_opt import *
from collections import Counter

def structural():
 profiles=[]
 for mask in range(128):
  J=[i for i in range(7) if mask>>i&1]; M=DS[:,J]; r=sp.Matrix(M).rank() if J else 0; typ='other'
  if r==2:
   Z=M.T.reshape(-1,2,2)
   if sp.Matrix(np.concatenate(Z,axis=1)).rank()==1: typ='left'
   if sp.Matrix(np.concatenate(Z,axis=0)).rank()==1: typ='right'
  profiles.append((len(J),r,typ))
 counts=np.zeros(15,dtype=int); forced=np.zeros(1<<14,bool)
 for x,(i,r,t) in enumerate(profiles):
  for y,(j,s,u) in enumerate(profiles):
   if r and s and (r+s>4 or (r==s==2 and {t,u}=={'left','right'})):
    counts[i+j]+=1; forced[((1<<14)-1)^(x|(y<<7))]=1
 a,b,r,pr,bd=enumerate_exact(SCHEMES['Orbit-III']); assert np.array_equal(forced,b)
 print('patternwise equality',counts.tolist(),flush=True)
 (O/'structural.json').write_text(json.dumps({'profile':[[*k,v] for k,v in Counter(profiles).items()],'forced_counts':counts.tolist(),'exact_match':True},indent=2))
 # quotient coordinates (unscaled): [N12,N21,N11-N22]. Validate paired quotients and both factor ranks.
 H=np.array([g.reshape(2,2,2,2).transpose(0,3,1,2).reshape(4,4) for g in G(S)])
 L=np.array([[0,0,1,0],[0,1,0,0],[-1,-1,1,1]])
 N=np.array([[1,0,1,0],[1,-1,0,0],[1,0,0,0]])
 for (i,j),l,n,sgn in zip([(1,3),(2,4),(5,6)],L,N,[1,1,-1]):
  assert np.array_equal(H[i],np.outer(l,n)); assert np.array_equal(H[i]+sgn*H[j],np.outer(l,np.eye(2,dtype=int).ravel())); assert np.array_equal(l@DS, np.eye(7,dtype=int)[i]+sgn*np.eye(7,dtype=int)[j])
 K=np.array([[n[1],n[2],n[0]-n[3]] for n in N]); assert sp.Matrix(L).rank()==3 and sp.Matrix(K).rank()==3
 print('quotient identities checked',flush=True)

def samples():
 z=json.loads((O/'optimized.json').read_text()); optU=np.array(z['U']); orig=SCHEMES['Orbit-III']; qU=build(I,I,I,np.diag([7,9])); names=['Orbit-III / ordinary','Orbit-III / weighted','Orbit-III-Q / weighted','Orbit-III-N / weighted']; Us=[orig,orig,qU,optU]; W=[False,True,True,True]
 ds=[]; stats=[]
 for name,U,weighted in zip(names,Us,W):
  # Exact power-of-two scaling, so integer encodings remain exactly representable.
  u=U.astype(float); u/=np.exp2(np.ceil(np.log2(np.max(np.abs(u),axis=2))))[:,:,None]
  a=G(u); w=np.prod(np.linalg.norm(u,ord=1,axis=2),axis=1); an=a/w[:,None]; D=T@np.linalg.pinv(an[ks] if weighted else a[ks],rcond=1e-12); D=D/w[ks][:,None,:] if weighted else D
  assert np.max(np.abs(D@a[ks]-T))<1e-8
  v=np.linalg.norm(D*w[ks][:,None,:],2,axis=(1,2)); stats.append([name,float(v.max()),float(np.quantile(v,.95)),float(np.median(v))]); ds.append((u,D,v))
 # use same masks for all methods: worst 8 per design + 20 random; preserve same set across all
 rng=np.random.default_rng(20261126); chosen=sorted(set(np.concatenate([np.argsort(v)[-8:] for _,_,v in ds]+[rng.choice(len(ks),20,replace=False)]).tolist()))
 print('masks',len(chosen),stats,flush=True); rows=[]; rec=[]
 for size in (64,256):
  for family in ('gaussian','scaled','cancellation'):
   for dtype in (np.float32,np.float64):
    rr=np.random.default_rng(711+size+['gaussian','scaled','cancellation'].index(family)); errs=[[] for _ in ds]; mx=[[] for _ in ds]
    for trial in range(10):
     x=rr.normal(size=(size,size)); y=rr.normal(size=(size,size)); h=size//2
     if family=='scaled': x*=np.geomspace(1e-3,1e3,size)[None,:]; y*=np.geomspace(1e3,1e-3,size)[:,None]
     if family=='cancellation': x[:,h:]=x[:,:h]+1e-4*x[:,h:]; y[h:,:]=-y[:h,:]+1e-4*y[h:,:]
     x=x.astype(dtype); y=y.astype(dtype); ref=(x.astype(np.longdouble)@y.astype(np.longdouble)).astype(float); denom=np.linalg.norm(ref)
     xb=x.reshape(2,h,2,h).transpose(0,2,1,3).reshape(4,h,h); yb=y.reshape(2,h,2,h).transpose(0,2,1,3).reshape(4,h,h)
     for i,(u,D,v) in enumerate(ds):
      Y=np.stack([np.einsum('i,ijk->jk',a.astype(dtype),xb)@np.einsum('i,ijk->jk',b.astype(dtype),yb) for a,b in u]); e=[]
      for k in chosen:
       out=np.einsum('ij,jkl->ikl',D[k].astype(dtype),Y[ks[k]]).reshape(2,2,h,h).transpose(0,2,1,3).reshape(size,size); err=float(np.linalg.norm(out.astype(float)-ref)/denom); e.append(err); rec.append([names[i],size,family,np.dtype(dtype).name,trial,k,err])
      errs[i].extend(e); mx[i].append(max(e))
    for i,er in enumerate(errs):
     row=[names[i],size,family,np.dtype(dtype).name,len(er),float(np.mean(er)),float(np.std(er,ddof=1)),float(np.quantile(er,.99)),float(max(er)),float(np.mean(mx[i]))]; rows.append(row)
    print(size,family,np.dtype(dtype).name,[(names[i],float(np.mean(er)),float(np.quantile(er,.99))) for i,er in enumerate(errs)],flush=True)
 for file,header,vals in [('optimization_stability.csv',['name','max','p95','median'],stats),('optimization_samples.csv',['name','size','family','dtype','trial','mask_index','relative_error'],rec),('optimization_summary.csv',['name','size','family','dtype','samples','mean','std','p99','max','mean_trial_max'],rows)]:
  with (O/file).open('w') as f: w=csv.writer(f); w.writerow(header); w.writerows(vals)
 (O/'optimization_masks.json').write_text(json.dumps({'mask_indices':chosen,'erased_workers':[[int(i+1) for i in patterns[3][k]] for k in chosen]},indent=2))
 plt.rcParams.update({'font.size':9,'pdf.fonttype':42}); fig,ax=plt.subplots(1,2,figsize=(7,2.6),sharey=False)
 for aa,dtype in zip(ax,['float32','float64']):
  for i,name in enumerate(names):
   vals=[x for x in rows if x[0]==name and x[1]==256 and x[3]==dtype]; xx=np.arange(3)+(i-1.5)*.13
   # empirical log-scale dispersion, as before
   for j,fam in enumerate(['gaussian','scaled','cancellation']):
    zz=np.log10([x[-1] for x in rec if x[0]==name and x[1]==256 and x[2]==fam and x[3]==dtype]); m=zz.mean(); sd=zz.std(ddof=1); aa.errorbar(xx[j],10**m,yerr=[[10**m-10**(m-sd)],[10**(m+sd)-10**m]],fmt='o',capsize=2,color=f'C{i}',label=name if j==0 else None); aa.scatter(xx[j],10**np.quantile(zz,.99),marker='_',color=f'C{i}',s=35)
  aa.set_yscale('log'); aa.set_xticks(range(3),['Gaussian','Scaled','Cancellation']); aa.set_title(dtype.upper()); aa.grid(alpha=.2); aa.set_ylabel('Relative Frobenius error')
 handles,labels=ax[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=8); fig.tight_layout(rect=[0,.18,1,1]); fig.savefig(F/'optimization.pdf',bbox_inches='tight'); plt.close(fig)
if __name__=='__main__': structural(); samples()
