"""Generate presentation figures from the saved validation summary.

Run: python presentation/create_figures.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'results_summary.json').read_text())
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)
NAVY = '#253d58'
BLUE = '#416d9b'
GRAY = '#a0aab4'
ORANGE = '#c8823b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.titlesize': 15,
                     'axes.labelsize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.axisbelow': True, 'savefig.facecolor': 'white'})


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, facecolor='white')
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.set(xlim=(0, 12.8), ylim=(0, 7.2)); ax.axis('off')
    ax.text(.7, 6.5, 'Crash analysis pipeline', fontsize=20, fontweight='bold', color=NAVY)
    ax.text(.7, 6.03, 'Offline processing of complete video clips', fontsize=12, color='#5c6b78')
    def box(x,y,w,h,title,detail):
        ax.add_patch(Rectangle((x,y),w,h,facecolor='#f6f8fa',edgecolor='#8092a4',linewidth=1.3))
        ax.text(x+w/2,y+h*.65,title,ha='center',va='center',fontsize=14,fontweight='bold',color=NAVY)
        ax.text(x+w/2,y+h*.32,detail,ha='center',va='center',fontsize=11,color='#425366',linespacing=1.35)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,linewidth=1.4,color='#536b80'))
    box(.8,3.7,2.2,1.35,'Traffic video','Frames sampled\nat 4 fps')
    box(3.55,3.7,2.2,1.35,'ResNet-18','Frozen frame\nfeatures')
    box(6.3,3.7,2.2,1.35,'Bi-GRU','Crash time\nand type')
    box(9.05,3.7,2.6,1.35,'Predictions','Time and one of\nfive crash types')
    for x in [3,5.75,8.5]: arrow((x,4.375),(x+.5,4.375))
    box(6.3,1.35,2.2,1.35,'YOLOv8s','Detect vehicles\nat predicted time')
    box(9.05,1.35,2.6,1.35,'Pair selection','Enclosing crash-area\nbounding box')
    arrow((7.4,3.7),(7.4,2.7)); arrow((8.5,2.025),(9.0,2.025))
    ax.text(.8,.63,'YOLO localization is a separate baseline using the GRU-predicted time.',fontsize=11,color='#586878')
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1); save(fig,'approach_pipeline.png')


def gru_results():
    g,b=DATA['gru'],DATA['simple_baseline']
    fig,axes=plt.subplots(1,3,figsize=(12.8,7.2))
    fig.suptitle('Crash type and time: validation results',x=.08,y=.92,ha='left',fontsize=20,fontweight='bold',color=NAVY)
    fig.text(.08,.87,'Source-grouped validation set · 75 real clips',fontsize=12,color='#5c6b78')
    specs=[('Accuracy', [100*b['accuracy'],100*g['accuracy']], '%', 65),
           ('Macro F1', [b['macro_f1'],g['macro_f1']], '', .45),
           ('Mean time error', [b['time_mae'],g['time_mae']], ' s', 4)]
    for ax,(title,values,unit,upper) in zip(axes,specs):
        bars=ax.bar([0,1],values,color=[GRAY,BLUE],width=.52)
        ax.set_title(title,loc='left',fontweight='bold',color=NAVY,pad=15)
        ax.set_xticks([0,1],['Simple\nbaseline','ResNet +\nGRU']);ax.set_ylim(0,upper)
        ax.grid(axis='y',color='#e3e7eb',linewidth=.8);ax.tick_params(length=0)
        for rect,value in zip(bars,values):
            label=(f'{value:.1f}' if unit=='%' else f'{value:.2f}')+unit
            ax.text(rect.get_x()+rect.get_width()/2,rect.get_height()+upper*.025,label,ha='center',fontsize=12)
        ax.text(.0,-.23,'Lower is better' if unit==' s' else 'Higher is better',transform=ax.transAxes,fontsize=10,color='#5c6b78')
    fig.text(.08,.08,'Baselines: most common training class and median training crash time.',fontsize=11,color='#5c6b78')
    fig.subplots_adjust(left=.08,right=.96,bottom=.25,top=.78,wspace=.42);save(fig,'gru_results.png')


def localization():
    x=DATA['localization']; labels=['Fixed training box','Single YOLO vehicle','Nearby YOLO pair','Nearby pair: labeled time*']
    values=[x[k]['mean_iou'] for k in ('fixed','single_predicted','pair_predicted','pair_labeled_time_oracle')]
    fig,ax=plt.subplots(figsize=(12.8,7.2));y=np.arange(len(labels));bars=ax.barh(y,values,color=[GRAY,GRAY,BLUE,ORANGE],height=.58)
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,.29);ax.set_xlabel('Mean bounding-box IoU (higher is better)',labelpad=12)
    ax.grid(axis='x',color='#e3e7eb',linewidth=.8);ax.tick_params(length=0,pad=8)
    for rect,val in zip(bars,values): ax.text(val+.006,rect.get_y()+rect.get_height()/2,f'{val:.3f}',va='center',fontsize=12)
    fig.text(.08,.91,'Crash localization: validation results',fontsize=20,fontweight='bold',color=NAVY)
    fig.text(.08,.86,'Source-grouped validation set · 75 real clips',fontsize=12,color='#5c6b78')
    fig.text(.08,.09,'*Labeled time is an oracle diagnostic; the correct crash time is supplied.',fontsize=11,color='#5c6b78')
    fig.subplots_adjust(left=.30,right=.95,bottom=.22,top=.77);save(fig,'localization_results.png')


def confusion():
    matrix=np.array(DATA['gru']['confusion']);labels=['Single','T-bone','Rear-end','Sideswipe','Head-on']
    fig,ax=plt.subplots(figsize=(12.8,7.2)); im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=matrix.max())
    ax.set_xticks(range(5),labels,rotation=25,ha='right');ax.set_yticks(range(5),labels)
    ax.set_xlabel('Predicted collision type',labelpad=12);ax.set_ylabel('Labeled collision type',labelpad=12)
    ax.tick_params(length=0,pad=8)
    for i in range(5):
        for j in range(5): ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=14,color='white' if matrix[i,j]>matrix.max()/2 else '#23384d')
    fig.colorbar(im,ax=ax,shrink=.78,label='Number of clips',pad=.05)
    fig.text(.08,.91,'Collision-type confusion matrix',fontsize=20,fontweight='bold',color=NAVY)
    fig.text(.08,.86,'GRU · source-grouped validation set · 75 real clips',fontsize=12,color='#5c6b78')
    fig.subplots_adjust(left=.19,right=.87,bottom=.22,top=.79);save(fig,'gru_confusion_matrix.png')


if __name__ == '__main__':
    pipeline();gru_results();localization();confusion();print(f'Wrote figures to {OUT}')
