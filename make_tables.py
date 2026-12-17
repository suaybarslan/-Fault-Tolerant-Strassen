"""Build manuscript tables and geometric illustration from experiment outputs."""
from experiments import *
import pandas as pd
from matplotlib.patches import Polygon
r=json.loads((O/'enumerators.json').read_text()); stab=pd.read_csv(O/'stability.csv'); fl=pd.read_csv(O/'floating.csv'); corr=pd.read_csv(O/'correlated.csv'); latm=pd.read_csv(O/'latency_models.csv')
if (O/'epc_floating.csv').exists(): fl=pd.concat([fl,pd.read_csv(O/'epc_floating.csv')],ignore_index=True)
def name(n):return n.replace('Poly9','EPC')
def sci(x):
 if not x:return '0'
 a,e=f'{x:.2e}'.split('e');return f'${a}\\times10^{{{int(e)}}}$'
def table(label,caption,cols,head,rows):
 return '\\begin{table}[!t]\n\\centering\\caption{'+caption+'}\\label{'+label+'}\\scriptsize\n\\begin{tabular}{@{}'+cols+'@{}}\\toprule\n'+ ' & '.join(head)+' \\\\\midrule\n'+'\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)+'\n\\bottomrule\\end{tabular}\n\\end{table}\n'
q=[]
main=['S','Rep-2','SW','SW-P1','SW-P2','SW-2P','SW-new','Rep-3','Orbit-I','Orbit-II','Orbit-III','Rep-4','Pluto-9','Pluto-11','Pluto-13','Poly9-12','Poly9-14']
q.append(table('tab:main','Exact recovery parameters and normalized exponential mean. $K=N-d_T+1$.','lrrrrrr',['Scheme','$N$','$r$','$d_T$','$K$','$A_{d_T}$','$\\mathbb E[T_c]$'],[(name(n),r[n]['N'],r[n]['rank'],r[n]['d'],r[n]['N']-r[n]['d']+1,r[n]['A_d'],f"{r[n]['mean_exp']:.3f}") for n in main]))
q.append(table('tab:patterns','Fatal erasure counts for selected integer schemes.','lrrrrr',['Scheme','$A_2$','$A_3$','$A_4$','$A_5$','$A_6$'],[(n,*r[n]['counts'][2:7]) for n in ['SW','SW-2P','SW-new','Orbit-I','Orbit-II','Orbit-III','Pluto-13']]))
q.append(table('tab:prob','Exact independent failure probabilities at four values of $p$.','lrrrr',['Scheme','.01','.05','.10','.20'],[(name(n),*(sci(float(pf(r[n]['counts'],p))) for p in [.01,.05,.1,.2])) for n in ['SW-2P','SW-new','Orbit-I','Orbit-III','Pluto-13','Rep-3','Poly9-14']]))
q.append(table('tab:latmulti','Mean / 99th-percentile time for unit-mean worker models.','lrrrr',['Scheme','Exp.','Weibull','Lognorm.','Pareto'],[(name(n),*(f'{a["mean"]:.2f}/{a["p99"]:.2f}' for _,a in latm[latm.scheme==n].iterrows())) for n in ['SW-2P','SW-new','Orbit-I','Orbit-III','Pluto-13','Rep-3','Poly9-14']]))
q.append(table('tab:corr','Group-correlated failure at $p=.02,q=.05$ (three placements).','lrrr',['Scheme','Paired','Adjacent','Random'],[(n,*(sci(float(corr[(corr.scheme==n)&(corr.placement==pl)&(corr.q==.05)].pf.iloc[0])) for pl in ['paired','contiguous','random'])) for n in ['SW','Orbit-I','Orbit-III']]))
rows=[]
for n in ['SW','SW-2P','SW-new','Orbit-I','Orbit-II','Orbit-III','Pluto-13']:
 s=r[n]['d']-1; a=stab[(stab.scheme==n)&(stab.erasures<=s)]; rows.append((n,s,f'{a.gamma.max():.2f}',f'{a.weighted_gamma.max():.2f}'))
if (O/'epc_stability.json').exists():
 ep=json.loads((O/'epc_stability.json').read_text());rows.append(('EPC-14',3,f"{ep['max_gamma']:.2e}",f"{ep['max_weighted_gamma']:.2e}"))
q.append(table('tab:stab','Maximum decoder norms for the integer schemes through $s$ erasures; EPC evaluated at exactly three erasures.','lrrr',['Scheme','$s$','$\\max\\|D^*\\|_2$','$\\max\\Lambda$'],rows))
for dtype in ['float32','float64']:
 rows=[]
 for n in ['SW-2P','SW-new','Orbit-I','Orbit-II','Orbit-III','Pluto-13','EPC-14']:
  a=fl[(fl.scheme==n)&(fl['size']==256)&(fl['dtype']==dtype)]
  if len(a): rows.append((n,*(sci(float(a[a.distribution==d].p99.iloc[0])) for d in ['gaussian','scaled','cancellation'])))
 q.append(table('tab:float' if dtype=='float32' else 'tab:float64',f'Empirical 99th-percentile relative error at $n=256$, {dtype.upper()}.','lrrr',['Scheme','Gaussian','Scaled','Cancellation'],rows))
(ROOT/'tables.tex').write_text('\n'.join(q))
# Conceptual plane intersection (schematic projection of 4D matrix space).
plt.rcParams.update({'font.size':10,'figure.figsize':(4.0,2.3),'pdf.fonttype':42});fig,ax=plt.subplots();ax.add_patch(Polygon([[.2,.9],[2.8,.9],[3.6,2.2],[1,2.2]],closed=True,fc='#a9c8e7',ec='#285b8b',alpha=.75));ax.add_patch(Polygon([[1.25,.15],[2.5,.15],[2.9,2.7],[1.65,2.7]],closed=True,fc='#f5cda1',ec='#ad5d17',alpha=.67));ax.plot([1.54,2.81],[1.55,1.55],color='#1b1b1b',lw=2.4);ax.text(.35,1.07,r'$U=\{ux^T\}$',color='#164672');ax.text(2.76,2.52,r'$V=\{yv^T\}$',color='#984c10',ha='right');ax.annotate(r'$\operatorname{span}(uv^T)$',xy=(2.15,1.55),xytext=(3.8,.4),arrowprops={'arrowstyle':'->','lw':1},ha='right');ax.set(xlim=(0,4),ylim=(0,2.9));ax.axis('off');savefig('geometry')
