"""Independent data-based renderings of manuscript Figures 1–7."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
out=root/'figures_generated'; out.mkdir(exist_ok=True)
def read(name):
    with (root/'results'/name).open(newline='') as f: return list(csv.DictReader(f))
def save(fig,n):
    fig.tight_layout(); fig.savefig(out/f'Figure{n}.png',dpi=250); fig.savefig(out/f'Figure{n}.pdf'); plt.close(fig)
base=read('baseline_cycles.csv'); names=['Logistic','Symmetric tent','Skew-tent p=3/8']
fig,ax=plt.subplots(figsize=(8,3))
for i,name in enumerate(names):
    rows=[r for r in base if r['bits']=='16' and r['map']==name and r['endpoint']=='sat']; left=0; maximum=max(int(r['state_period']) for r in rows)
    for r in sorted(rows,key=lambda r:int(r['basin_size']),reverse=True):
        w=int(r['basin_size'])/65536*100; ax.barh(i,w,left=left,color='#3979b6' if int(r['state_period'])==maximum else '#b8bec5',edgecolor='white'); left+=w
ax.set_yticks(range(3),names); ax.set_xlabel('Share of seeds (%)'); ax.invert_yaxis(); save(fig,1)
fig,axes=plt.subplots(1,2,figsize=(8,3))
for ax,wrap in zip(axes,[False,True]):
    pos={'a':(.1,.75),'b':(.1,.25),'h':(.48,.5),'c':(.86,.8),'0':(.86,.2)}
    for n,(x,y) in pos.items(): ax.text(x,y,n,ha='center',va='center',bbox=dict(boxstyle='circle',fc='white',ec='black'))
    for a,b in [('a','h'),('b','h'),('h','0' if wrap else 'c')]: ax.annotate('',pos[b],pos[a],arrowprops=dict(arrowstyle='->',shrinkA=12,shrinkB=12))
    for n in ['c','0']:
        x,y=pos[n]; ax.annotate('',(x+.02,y+.02),(x-.02,y+.02),arrowprops=dict(arrowstyle='->',connectionstyle='arc3,rad=-2',shrinkA=0,shrinkB=0))
    ax.set(xlim=(-.05,1.05),ylim=(0,1),title='Wrapping' if wrap else 'Saturation'); ax.axis('off')
save(fig,2)
fig,ax=plt.subplots()
for b in [8,12,16]:
    r=[x for x in read('sweep_full_grid.csv') if int(x['bits'])==b]; ax.plot([int(x['j'])/32 for x in r],[int(x['lambda_max']) for x in r],'.-',label=f'{b} bits')
ax.set(yscale='log',xlabel='Peak p',ylabel='Maximum cycle length'); ax.legend(); save(fig,3)
r=read('ref_table7.csv'); fig,ax=plt.subplots(figsize=(9,4)); x=list(range(len(r))); m=[float(a['ref_mean']) for a in r]; ax.bar([i-.18 for i in x],[int(a['obs_lambda_max']) for a in r],.36,label='Observed'); ax.bar([i+.18 for i in x],m,.36,label='Reference mean',yerr=[[v-float(a['ref_p025']) for a,v in zip(r,m)],[float(a['ref_p975'])-v for a,v in zip(r,m)]],capsize=3); ax.set_xticks(x,[a['map'] for a in r],rotation=15,ha='right'); ax.set_ylabel('Maximum cycle length'); ax.legend(); save(fig,4)
fig,ax=plt.subplots()
for name in names:
    r=[a for a in read('baseline_table8.csv') if a['map']==name]; ax.plot([int(a['bits']) for a in r],[100*int(a['msb_const'])/2**int(a['bits']) for a in r],'o',label=name)
ax.set(yscale='log',xlabel='Fractional bits',ylabel='Constant MSB seeds (%)'); ax.legend(); save(fig,5)
fig,ax=plt.subplots()
for d in [128,64,32]:
    r=read(f'grid_{d-1}pt.csv') if d!=32 else [a for a in read('sweep_full_grid.csv') if a['bits']=='16']; ax.plot([int(a['j'])/d for a in r],[int(a['lambda_max']) for a in r],'-' if d==128 else 'o',label=f'{d-1}-point grid',markersize=3)
ax.set(yscale='log',xlabel='Peak p',ylabel='Maximum cycle length'); ax.legend(); save(fig,6)
fig,ax=plt.subplots(); r=read('highprec_table11.csv')
for name in dict.fromkeys(a['map'] for a in r):
    rows=[a for a in r if a['map']==name]; ax.plot([int(a['bits']) for a in rows],[int(a['lambda_max']) for a in rows],'o-',label=name)
ax.set(yscale='log',xlabel='Fractional bits',ylabel='Maximum cycle length'); ax.legend(); save(fig,7)
print('Figures 1–7 exported to',out)
