"""Recreate presentation figures from the saved grouped-validation summary.

Run: python presentation/create_figures.py
Requires matplotlib and numpy. The compact summary is checked in alongside this
script so figures can be recreated without the dataset or model checkpoints.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / 'results_summary.json').read_text())
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white'})


def pipeline():
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.axis('off'); ax.set_xlim(0, 12); ax.set_ylim(0, 4)
    def box(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.14', facecolor=color, edgecolor='none'))
        ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=12, weight='bold', color='#163252')
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=17, linewidth=2, color='#53677a'))
    box(.2,1.45,1.8,1,'Traffic video\n4 fps frames','#e6edf7')
    box(2.5,1.45,2,1,'ResNet-18\nfrozen features','#dcefe8')
    box(5,1.45,2,1,'Bidirectional\nGRU','#dcefe8')
    box(7.5,2.65,2,1,'Crash time\nand type','#fcebcf')
    box(7.5,.3,2,1,'YOLO on\npredicted frame','#e6edf7')
    box(10,.3,1.7,1,'Vehicle-pair\ncrash box','#fcebcf')
    for a,b in [((2.05,1.95),(2.42,1.95)),((4.55,1.95),(4.92,1.95)),
                ((7.05,2.1),(7.42,2.9)),((8.5,2.57),(8.5,1.38)),((9.55,.8),(9.92,.8))]: arrow(a,b)
    fig.suptitle('Crash time, type, and location pipeline',fontsize=17,weight='bold')
    fig.tight_layout(); fig.savefig(OUT/'approach_pipeline.png',dpi=180,bbox_inches='tight'); plt.close(fig)


def gru_results():
    g, b = D['gru'], D['simple_baseline']
    specs = [('Collision-type accuracy ↑',['Majority class','ResNet + GRU'],[100*b['accuracy'],100*g['accuracy']],'%',100),
             ('Macro F1 ↑',['Majority class','ResNet + GRU'],[b['macro_f1'],g['macro_f1']],'',1),
             ('Mean time error ↓',['Median time','ResNet + GRU'],[b['time_mae'],g['time_mae']],' s',4)]
    fig, axs = plt.subplots(1,3,figsize=(13,4))
    for ax,(title,labels,values,suffix,upper) in zip(axs,specs):
        bars=ax.bar(labels,values,color=['#aab8c7','#188f86'],width=.55)
        ax.set_title(title,weight='bold'); ax.set_ylim(0,max(upper,max(values)*1.2)); ax.tick_params(axis='x',labelsize=10)
        for rect,val in zip(bars,values):
            label=(f'{val:.1f}' if suffix=='%' else f'{val:.2f}')+suffix
            ax.text(rect.get_x()+rect.get_width()/2,rect.get_height()+upper*.025,label,ha='center',fontsize=11)
    fig.suptitle(f"GRU vs simple baselines · grouped validation ({D['validation_clips']} real clips)",weight='bold',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.9]); fig.savefig(OUT/'gru_results.png',dpi=180,bbox_inches='tight'); plt.close(fig)


def localization():
    x=D['localization']; names=['Fixed training box','YOLO single vehicle\npredicted time',
        'YOLO nearby pair\npredicted time','YOLO nearby pair\nlabeled time (oracle)']
    vals=[x[k]['mean_iou'] for k in ('fixed','single_predicted','pair_predicted','pair_labeled_time_oracle')]
    fig,ax=plt.subplots(figsize=(10,5));bars=ax.barh(names,vals,color=['#aab8c7','#7b9ab4','#188f86','#efa544'])
    ax.invert_yaxis();ax.set_xlim(0,max(.28,max(vals)*1.2));ax.set_xlabel('Mean box IoU (higher is better)')
    ax.set_title(f"Localization baselines · grouped validation ({D['validation_clips']} clips)",fontsize=15,weight='bold')
    for rect,val in zip(bars,vals): ax.text(val+.005,rect.get_y()+rect.get_height()/2,f'{val:.3f}',va='center')
    fig.text(.12,.01,'Oracle uses the labeled crash time; it is a diagnostic, not an end-to-end result.',fontsize=10)
    fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(OUT/'localization_results.png',dpi=180,bbox_inches='tight');plt.close(fig)


def confusion():
    matrix=np.array(D['gru']['confusion']); labels=D['classes'];fig,ax=plt.subplots(figsize=(7,5.7))
    im=ax.imshow(matrix,cmap='Blues');fig.colorbar(im,ax=ax,label='Number of clips')
    ax.set_xticks(range(len(labels)),labels,rotation=30,ha='right');ax.set_yticks(range(len(labels)),labels)
    ax.set_xlabel('Predicted collision type');ax.set_ylabel('Labeled collision type')
    ax.set_title(f"GRU collision-type predictions\nGrouped validation split ({D['validation_clips']} clips)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    fig.tight_layout();fig.savefig(OUT/'gru_confusion_matrix.png',dpi=180,bbox_inches='tight');plt.close(fig)


if __name__ == '__main__':
    pipeline(); gru_results(); localization(); confusion()
    print(f'Wrote figures to {OUT}')
