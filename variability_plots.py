"""Plot dispersion from reproduced floating samples and exact probability models."""
from experiments import *
from scipy.integrate import quad
from scipy.stats import lognorm
import pandas as pd
R=json.loads((O/'enumerators.json').read_text()); bads=np.load(O/'failure_masks.npz')
plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2,'pdf.fonttype':42,'axes.axisbelow':True,'legend.frameon':False})
colors=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9','#444444']; markers=['o','s','^','D','v','P','X']
# Model-based completion-time moments: not confidence intervals.
surv={'Exponential':lambda t:np.exp(-t), 'Weibull(0.7)':lambda t:np.exp(-(t*math.gamma(1+1/.7))**.7), 'Lognormal(1)':lambda t:lognorm.sf(t,s=1,scale=np.exp(-.5)), 'Pareto(2)':lambda t:min(1.,(.5/t)**2) if t else 1.}
lm=pd.read_csv(O/'latency_models.csv'); vals=[]
for row in lm.itertuples():
    a=R[row.scheme]['counts']; fn=surv[row.distribution]; f=lambda t:float(pf(a,fn(t))); second=quad(lambda t:2*t*f(t),0,np.inf,epsabs=1e-9)[0]; vals.append(math.sqrt(max(0,second-row.mean**2)))
lm['std']=vals; lm['variance']=lm['std']**2; lm.to_csv(O/'latency_variability.csv',index=False)
fig,ax=plt.subplots(figsize=(4,2.8)); selected=['SW-2P','Orbit-III','Pluto-13','Rep-3','Poly9-14']; x=np.arange(4)
for name,dx,c,m in zip(selected,np.linspace(-.32,.32,5),colors,markers):
    z=lm[lm.scheme==name].set_index('distribution').loc[list(surv)]; ax.errorbar(x+dx,z['mean'],yerr=z['std'],fmt=m,c=c,ms=4,capsize=2,elinewidth=1,label=name.replace('Poly9','EPC')); ax.scatter(x+dx,z.p99,marker='_',c=c,s=36,linewidths=1)
ax.set_xticks(x,['Exp.','Weibull','Lognormal','Pareto']); ax.set_ylabel('Normalized completion time'); ax.set_ylim(bottom=0); ax.legend(loc='upper center',bbox_to_anchor=(.5,1.24),ncol=3,fontsize=7,columnspacing=1); fig.tight_layout(); fig.savefig(F/'latency_variability.pdf',bbox_inches='tight'); plt.close(fig)
# Each sampled placement has an exact conditional failure probability.
rng=np.random.default_rng(712); m=np.arange(1<<14); qs=np.linspace(0,.1,21); p=.02; group=qs+(1-qs)*p*p; single=(1-qs)*p*(1-p); double=(1-qs)*(1-p)**2
weights=np.array([group**(i//8)*single**(i%8)*double**max(0,7-i//8-i%8) if i//8+i%8<=7 else np.zeros(len(qs)) for i in range(64)])
cn=['SW','Orbit-I','Orbit-III']; rec=[]
for idx in range(200):
    perm=rng.permutation(14).reshape(7,2); zeros=np.zeros(len(m),int); ones=zeros.copy()
    for i,j in perm:
        k=((m>>i)&1)+((m>>j)&1); zeros+=k==0; ones+=k==1
    code=8*zeros+ones
    for name in cn:
        probs=np.bincount(code[bads[name]],minlength=64)@weights
        rec.extend((name,idx,float(q),float(y)) for q,y in zip(qs,probs))
cr=pd.DataFrame(rec,columns=['scheme','placement_draw','q','pf']); cr.to_csv(O/'placement_samples.csv',index=False)
cs=cr.groupby(['scheme','q']).pf.agg(mean='mean',std='std',p10=lambda s:s.quantile(.1),p90=lambda s:s.quantile(.9)).reset_index(); cs.to_csv(O/'placement_variability.csv',index=False)
fig,axs=plt.subplots(3,1,figsize=(4,4.2),sharex=True); co=pd.read_csv(O/'correlated.csv')
for ax,name in zip(axs,cn):
    z=cs[cs.scheme==name]; ax.fill_between(z.q.to_numpy(),z.p10.to_numpy(),z.p90.to_numpy(),color='#56B4E9',alpha=.25,label='Random 10–90%'); ax.semilogy(z.q,z['mean'],color='#0072B2',lw=1.3,label='Random mean')
    for pl,ls,c in [('paired','--','#D55E00'),('contiguous',':','#009E73')]:
        a=co[(co.scheme==name)&(co.placement==pl)]; ax.semilogy(a.q,a.pf,ls,marker='.',ms=3,c=c,label={'paired':'Paired','contiguous':'Adjacent'}[pl])
    ax.text(.02,.92,name,transform=ax.transAxes,va='top',fontweight='bold'); ax.set_xlim(0,.1)
axs[1].set_ylabel('Output failure probability'); axs[-1].set_xlabel('Group outage probability'); axs[0].legend(loc='upper center',bbox_to_anchor=(.5,1.38),ncol=2,fontsize=7,columnspacing=.9); fig.subplots_adjust(top=.84,hspace=.18); fig.savefig(F/'correlated.pdf',bbox_inches='tight'); plt.close(fig)
print('Latency and placement outputs ready')
# Positive errors span orders of magnitude; use geometric mean and log-space SD.
fl=pd.read_csv(O/'floating_variability.csv'); selected=['SW-2P','SW-new','Orbit-I','Orbit-II','Orbit-III','Pluto-13']; x=np.arange(3); offsets=np.linspace(-.36,.36,len(selected)); distnames=['gaussian','scaled','cancellation']
fig,axs=plt.subplots(2,1,figsize=(4.0,4.1),sharex=True)
for ax,dtype in zip(axs,['float32','float64']):
    for name,dx,c,mk in zip(selected,offsets,colors,markers):
        z=fl[(fl.scheme==name)&(fl['size']==256)&(fl.dtype==dtype)].set_index('distribution').loc[distnames]; gm=z.geomean.to_numpy(); factor=10**z.log10_std.to_numpy(); ax.errorbar(x+dx,gm,yerr=[gm-gm/factor,gm*factor-gm],fmt=mk,ms=3.8,c=c,capsize=2,elinewidth=.9,label=name); ax.scatter(x+dx,z.p99,marker='_',s=28,c=c,linewidths=.9)
    ax.set_yscale('log'); ax.set_ylabel('Relative error'); ax.text(.02,.94,dtype.upper().replace('FLOAT','FP'),transform=ax.transAxes,va='top',fontweight='bold'); ax.set_xlim(-.5,2.5)
axs[-1].set_xticks(x,['Gaussian','Scaled','Cancellation']); axs[0].legend(loc='upper center',bbox_to_anchor=(.5,1.33),ncol=3,fontsize=7,columnspacing=.8,handletextpad=.3)
fig.subplots_adjust(top=.83,bottom=.1,hspace=.2); fig.savefig(F/'floating.pdf',bbox_inches='tight'); plt.close(fig)
print('Floating dispersion plot ready')
