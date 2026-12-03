"""Render final fly Fig3 f-h from archived numeric sources; no model replay."""
from pathlib import Path
import matplotlib.pyplot as plt
import plot_figure3_baseline_seed5 as original
ROOT=Path(__file__).resolve().parents[1]

def render(source,out):
    out.mkdir(parents=True,exist_ok=True)
    original.OUT=source
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'svg.fonttype':'none','pdf.fonttype':42})
    for name,draw,size in [('figure3_f_training',lambda f:original.curves(f,(.20,.08,.75,.86)),(3.8,6)),('figure3_g_heatmaps',lambda f:original.heatmaps(f,(.09,.19,.86,.66),max_step=350,colorbar_label='Robust normalized value'),(7.8,2.8)),('figure3_h_timing',lambda f:original.histogram(f,(.17,.24,.79,.60),display_range=(-425,600)),(4.35,2.55))]:
        fig=plt.figure(figsize=size);draw(fig)
        for ext in ['png','pdf','svg']:fig.savefig(out/(name+'.'+ext),dpi=400,facecolor='white')
        plt.close(fig)
    print(out,flush=True)
def main():render(ROOT/'results/figure3',ROOT/'reproduced/figure3')
if __name__=='__main__':main()
