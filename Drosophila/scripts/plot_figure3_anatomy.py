"""Two publication figures using real MaleCNS anatomy and recorded model activity."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/malecns-paper-mpl')
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib import patheffects

HERE=Path(__file__).resolve().parents[1]
OUT=HERE/'reproduced/figure3_anatomy';OUT.mkdir(exist_ok=True,parents=True)
DATA=HERE/'data/anatomy_overview'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
                     'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'svg.fonttype':'none',
                     'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
atlas=np.load(DATA/'atlas_mapping.npz');mask=(atlas['groups']<3)&(atlas['node_indices']>=0)
idx=atlas['node_indices'][mask];soma=atlas['positions'][mask].astype(float)*.008 # micrometres
nodes=pd.read_parquet(DATA/'nodes.parquet').set_index('node_index')
ann=nodes.loc[idx]
orn_xyz=np.fromfile(DATA/'orn_synapses/centers.bin','<f4').reshape(-1,3).astype(float)*.008
orn_owners=np.fromfile(DATA/'orn_synapses/center_nodes.bin','<i4')
orn_idx=np.unique(orn_owners)
classes={'PN':'ALPN','KC':'Kenyon_Cell','MBON':'MBON'}
group_idx={'ORN':orn_idx,**{k:idx[ann['class'].eq(v).to_numpy()] for k,v in classes.items()}}
group_xyz={'ORN':orn_xyz,**{k:soma[ann['class'].eq(v).to_numpy()] for k,v in classes.items()}}
colors={'ORN':'#D97800','PN':'#0072B2','KC':'#009E73','MBON':'#B03478'}
anatomy_colors={'ORN':'#D36600','PN':'#0055AD','KC':'#007C50','MBON':'#A60B64'}
counts={k:len(v) for k,v in group_idx.items()}
assert counts=={'ORN':2639,'PN':680,'KC':4050,'MBON':96}
assert np.isin(orn_idx,np.load(DATA/'orn_node_indices.npy')).all()
assert sum(map(len,group_idx.values()))==len(np.unique(np.concatenate(list(group_idx.values()))))
# Same XY view as the interactive viewer. Labels are native axes, not inferred orientation.
center=(soma.min(0)+soma.max(0))/2

def projected(xyz):return np.column_stack((xyz[:,0]-center[0],-(xyz[:,1]-center[1])))
bg=projected(soma)
P={k:projected(v) for k,v in group_xyz.items()}
lo=bg.min(0);hi=bg.max(0)
path_bounds=np.concatenate(list(P.values()));zoom_lo=path_bounds.min(0)-12;zoom_hi=path_bounds.max(0)+12

def anatomy_axis(ax,zoom=False):
    ax.scatter(bg[:,0],bg[:,1],s=.26,c='#64717E',alpha=.80,linewidths=0,rasterized=True)
    ax.set_aspect('equal');ax.axis('off')
    ax.set_xlim((lo[0]-8,hi[0]+8) if not zoom else (zoom_lo[0],zoom_hi[0]))
    ax.set_ylim((lo[1]-8,hi[1]+8) if not zoom else (zoom_lo[1],zoom_hi[1]))

def points(ax,k,small=False):
    p=P[k];sz={'ORN':1.6,'PN':3.2,'KC':1.6,'MBON':14.0}[k]
    if small:sz*=.65
    if k=='MBON':
        ax.scatter(p[:,0],p[:,1],s=sz,c=anatomy_colors[k],edgecolors='white',linewidths=.45,zorder=6,rasterized=True)
    else:ax.scatter(p[:,0],p[:,1],s=sz,c=anatomy_colors[k],alpha=.96 if k=='ORN' else 1.0,linewidths=0,zorder=3,rasterized=True)

# A compact conceptual illustration, matching the whole-brain / input-output layout.
fig=plt.figure(figsize=(7.2,8.0))
main=fig.add_axes([.02,.52,.96,.43]);anatomy_axis(main)
for k in group_idx:points(main,k)
bx=lo[0]+15;by=lo[1]+8
main.plot([bx,bx+100],[by,by],color='#394550',lw=1.4)
main.text(bx+50,by-10,'100 µm',ha='center',va='top',fontsize=9,color='#394550')
fig.text(.5,.967,'Olfactory pathway · MaleCNS v1.0',ha='center',fontsize=14)
for j,k in enumerate(group_idx):
    x=.12+j*.253
    fig.text(x,.485,k,ha='center',color=anatomy_colors[k],fontsize=16)
    n=97 if k=='MBON' else counts[k]
    fig.text(x,.458,f'{n:,} neurons'+('*' if k=='MBON' else ''),ha='center',fontsize=10,color=anatomy_colors[k])
    if j<3:fig.text(x+.1265,.486,'→',ha='center',color='#65717B',fontsize=17)
# A broad curved arrow links the anatomical overview to its abstract model.
canvas=fig.add_axes([0,0,1,1]);canvas.set_xlim(0,1);canvas.set_ylim(0,1);canvas.axis('off')
verts=[(.12,.441),(.35,.432),(.42,.405),(.45,.38),(.38,.38),(.50,.357),(.62,.38),(.55,.38),(.58,.405),(.65,.432),(.88,.441),(.12,.441)]
codes=[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.LINETO,MplPath.LINETO,MplPath.LINETO,MplPath.LINETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.CLOSEPOLY]
canvas.add_patch(PathPatch(MplPath(verts,codes),facecolor='#BCD5E4',edgecolor='none'))
# Input: odor vials and a small population-code glyph (illustration, not a data plot).
canvas.text(.17,.334,'Input',ha='center',fontsize=13)
canvas.text(.17,.307,'16 odor identities',ha='center',fontsize=9,color='#52606B')
for x,c,label in [(.065,'#D36600','Odor 1'),(.15,'#0072B2','Odor 2'),(.235,'#007C50','… 16')]:
    canvas.add_patch(Rectangle((x,.223),.045,.052,facecolor='white',edgecolor='#52606B',lw=1))
    canvas.add_patch(Rectangle((x+.003,.226),.039,.025,facecolor=c,edgecolor='none',alpha=.65))
    canvas.add_patch(Rectangle((x-.002,.276),.049,.009,facecolor='#52606B',edgecolor='none'))
    for dx,dy,r in [(.008,.005,.003),(.025,.012,.004),(.038,.004,.003)]:
        canvas.add_patch(Circle((x+dx,.285+dy),r,facecolor=c,edgecolor='none',alpha=.65))
    canvas.text(x+.0225,.209,label,ha='center',fontsize=7)
for j,v in enumerate([.15,.7,.3,.9,.2,.45,.1,.8]):
    canvas.add_patch(Rectangle((.07+j*.025,.151),.021,.027,facecolor=anatomy_colors['ORN'],alpha=v,edgecolor='none'))
canvas.text(.17,.128,'2,639-ORN input pattern',ha='center',fontsize=8,color=anatomy_colors['ORN'])
# Central model keeps the simple rectangle from the supplied sketch.
canvas.add_patch(Rectangle((.395,.105),.21,.24,facecolor='#F8FAFC',edgecolor='#344550',lw=1.3))
canvas.text(.5,.258,'Olfactory\npathway',ha='center',va='center',fontsize=13,linespacing=1.4)
for j,k in enumerate(group_idx):
    x=.423+j*.052
    ys=[.143,.16,.177] if j in (0,3) else [.135,.152,.169,.186]
    if j<3:
        for y in ys:
            for y2 in [.143,.16,.177]:canvas.plot([x,x+.052],[y,y2],c='#C8D0D7',lw=.45,zorder=1)
    for y in ys:canvas.add_patch(Circle((x,y),.0055,facecolor=anatomy_colors[k],edgecolor='white',lw=.4,zorder=3))
for x1,x2 in [(.29,.385),(.615,.715)]:
    canvas.add_patch(FancyArrowPatch((x1,.225),(x2,.225),arrowstyle='-|>',mutation_scale=15,lw=1.2,color='#52606B'))
# Output: a deliberately simple class-selection glyph, with no quantitative axes.
canvas.text(.84,.334,'Output',ha='center',fontsize=13)
canvas.text(.84,.307,'Odor classification',ha='center',fontsize=9,color='#52606B')
for y,label,width,c in [(.262,'Odor 1',.032,'#B8C4CE'),(.224,'Odor 2',.13,anatomy_colors['MBON']),(.166,'Odor 16',.022,'#B8C4CE')]:
    canvas.text(.785,y+.009,label,ha='right',va='center',fontsize=8,color=c if label=='Odor 2' else '#52606B')
    canvas.add_patch(Rectangle((.797,y),width,.019,facecolor=c,edgecolor='none'))
canvas.text(.83,.197,'⋮',ha='center',va='center',fontsize=14,color='#52606B')
canvas.text(.84,.128,'Prediction: Odor 2',ha='center',fontsize=9,fontweight='bold',color=anatomy_colors['MBON'])
fig.text(.5,.07,'MBON population response → learned readout → odor identity',ha='center',fontsize=9,color='#52606B')
fig.text(.04,.027,'*97 MBONs in the model; 96 mapped somata. Input/output illustrations are schematic.\nORN points: representative output sites; other populations: somata.',fontsize=7,color='#52606B',linespacing=1.5)
readout_info=dict(illustration='Conceptual odor vials, ORN population-code glyph, pathway model and class-selection bars; no quantitative data plotted',
                  input_neurons=2639,model_MBONs=97,mapped_MBONs=96,odor_classes=16)
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'figure1_pathway_positions.{ext}',dpi=450)
plt.close(fig)


print('PASS Fig3e anatomy: 96 mapped MBON somata, 97 model MBONs; original ORN/PN/KC coordinates')
