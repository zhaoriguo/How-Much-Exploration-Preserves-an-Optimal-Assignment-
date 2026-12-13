"""Plot terminal frontiers and label predictions using shipped results only."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from cooperation import DIR
out=Path(__file__).resolve().parent.parent/'figures'
out.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.6,'axes.spines.top':False,
  'axes.spines.right':False,'axes.linewidth':.7,'axes.labelcolor':'#242E38','axes.titleweight':'bold',
  'pdf.fonttype':42,'lines.linewidth':2.,'xtick.major.size':3,'ytick.major.size':3,
  'axes.prop_cycle':mpl.cycler(color=['#114E77','#B64420','#077467'])})
data={r['tag']:r['curve'] for r in json.loads((DIR/'design.json').read_text())}
fig,ax=plt.subplots(1,2,figsize=(5.82,2.92))
for i,designs in enumerate([['prescribed','varying'],['constant','variable']]):
    a=ax[i]
    a.set_title(['(a) Fixed schedules','(b) Retention choices'][i],loc='left',fontsize=10.0,pad=8)
    a.set_xlabel('Excess movement cap $L$')
    a.set_ylabel('Minimum work')
    a.grid(axis='y',color='#DDE4E8',linewidth=.6)
    xmax=max(data[tag][-1]['L'] for tag in designs)
    for tag,ls in zip(designs,['-','--']):
        x,y=np.array([(s['L'],s['cost']) for s in data[tag]]).T
        label={'prescribed':'Homogeneous','varying':'Heterogeneous','constant':'5 constants','variable':'125 sequences'}[tag]
        line=a.plot(np.r_[x,xmax],np.r_[y,y[-1]],ls=ls,label=label)[0]
        a.scatter(x[-1],y[-1],facecolor='white',edgecolor=line.get_color(),s=21,zorder=5)
    a.legend(frameon=False,fontsize=9.3,loc='upper right',handlelength=1.4,handletextpad=.4,borderaxespad=.0)
    a.set_xlim(-.02*xmax,1.03*xmax)
    a.set_xticks([0,3,6,9,12] if i==0 else [0,.2,.4,.6,.8])
fig.tight_layout(pad=.4,w_pad=1.0)
fig.savefig(out/'frontiers.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
