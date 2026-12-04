from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

root = Path(__file__).resolve().parent
runs = [(4_097, "Small synthetic", "small-cuda.json"), (1_000_000, "Million synthetic", "million-synthetic-cuda.json"), (1_000_000, "Public SIFT1M", "sift1m-cosine-cuda.json")]
styles = [('dense','PyTorch dense','#234E83','o','-'), ('blocked','PyTorch blocked','#5D6C80','s','--'), ('triton','TileK Triton','#0B806D','D','-')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.facecolor':'#F7FAFD','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#22324A','xtick.color':'#33445C','ytick.color':'#33445C'})
for field, stem, title, unit, factor, note in [
 ('p50_ms','latency','TileK trades batch speed for lower memory','Median latency per batch (ms)',1,'20 timed repetitions per case after 5 warmups; synchronized GPU wall time. Lower is better.'),
 ('gpu_peak_increment_torch_bytes','memory','TileK avoids the full score matrix','Extra GPU allocation (MiB)',2**20,'Peak additional memory measured by the PyTorch allocator; excludes resident input tensors. Lower is better.')]:
    fig, axes = plt.subplots(1, len(runs), figsize=(12.4,4.65), sharey=True, facecolor='white')
    fig.subplots_adjust(left=.107,right=.965,top=.74,bottom=.25,wspace=.17)
    for ax,(n,label,filename) in zip(axes,runs):
        data=json.loads((root/'benchmarks'/filename).read_text())
        assert data['n']==n and {r['ref_id_recall_at_k'] for r in data['measurements']} == {1.0}
        for method,name,color,marker,linestyle in styles:
            rows=sorted((r for r in data['measurements'] if r['method']==method),key=lambda r:r['batch_size'])
            ax.plot(range(len(rows)),[r[field]/factor for r in rows],label=name,color=color,marker=marker,linestyle=linestyle,linewidth=2.2,markersize=6)
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:g}'))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(range(3),[1,8,32])
        ax.grid(axis='y',which='major',color='#D8E2EF',linewidth=.75)
        ax.set_title(f'{label} · {n:,} vectors',loc='left',fontweight='bold',color='#172D45',pad=10)
        ax.set_xlabel('Query batch size')
    axes[0].set_ylabel(unit+' · log scale')
    fig.text(.055,.915,title,fontsize=20,fontweight='bold',color='#112943')
    fig.text(.055,.855,'NVIDIA T4  |  FP32 cosine similarity  |  128 dimensions  |  top 10  |  log y-axis',fontsize=10,color='#455C76')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.047,.074),ncol=3,frameon=False)
    fig.text(.055,.045,note,fontsize=8.5,color='#455C76')
    for ext in ['png','svg']:
        fig.savefig(root/'figures'/f'{stem}.{ext}',dpi=165,facecolor='white')
    plt.close(fig)
