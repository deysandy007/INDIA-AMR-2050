"""Plot forecast direction counts; default counts are from the user's successful network run.
Optional --input-dir validates counts against the two network output TSVs.
No forecasts refitted; no original files modified.
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

P = argparse.ArgumentParser(description=__doc__)
P.add_argument('--input-dir', type=Path, default=None)
P.add_argument('--out', type=Path, default=Path(r'D:\India AMR\Lancet final version\11_Supplementary_Forecast_Networks\Direction_summary'))
a = P.parse_args()
ORDER = ['Increasing', 'Decreasing', 'Constant', 'Increasing / Constant', 'Decreasing / Constant', 'Mixed']
COLORS = dict(zip(ORDER, ['#D55E00', '#0072B2', '#999999', '#E69F00', '#56B4E9', '#CC79A7']))
SPECIES = ['ECO', 'KPN']
REL = np.array([[182, 38, 18], [63, 82, 13]])
ARG = np.array([[38, 4, 1, 2, 1, 4], [13, 11, 0, 0, 3, 0]])
if a.input_dir is not None:
    r = pd.read_csv(a.input_dir / '02_Verified_relationships_with_domains.tsv', sep='\t')
    g = pd.read_csv(a.input_dir / '01_ARG_direction_summary.tsv', sep='\t')
    assert not r.duplicated(['Pathogen','ARG','Predictor']).any()
    assert not g.duplicated(['Pathogen','ARG']).any()
    assert len(r) == 396 and len(g) == 77
    assert set(r.ARG_Trend_95) <= set(ORDER[:3]) and set(g.Direction) <= set(ORDER)
    assert set(r.Pathogen) == set(g.Pathogen) == set(SPECIES)
    for frame, column, labels, expected in [(r,'ARG_Trend_95',ORDER[:3],REL),(g,'Direction',ORDER,ARG)]:
        observed = pd.crosstab(frame.Pathogen, frame[column]).reindex(index=SPECIES,columns=labels,fill_value=0).to_numpy()
        if not np.array_equal(observed, expected):
            raise ValueError('Network TSV counts differ from the recorded execution log')
    provenance = 'Network TSV counts checked against successful execution log'
else:
    provenance = 'Counts transcribed from successful network execution log; no raw TSV verification'

out = a.out
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'], 'font.size':8,'svg.fonttype':'none','axes.linewidth':.75,'savefig.facecolor':'white'})
fig, axes = plt.subplots(2, 1, figsize=(180/25.4, 150/25.4), gridspec_kw={'height_ratios':[3,6]})
fig.subplots_adjust(left=.235,right=.855,top=.91,bottom=.14,hspace=.52)
rows=[]
for ax, panel, level, matrix, labels in zip(axes,['A','B'],['ARG–indicator relationships','Species-specific ARGs'],[REL,ARG],[ORDER[:3],ORDER]):
    y = np.arange(len(labels))
    for i, sp in enumerate(SPECIES):
        total = matrix[i].sum()
        vals = 100*matrix[i]/total
        pos = y+(-.18 if i==0 else .18)
        ax.barh(pos,vals,height=.29,color=[COLORS[l] for l in labels],edgecolor='#333333',linewidth=.35,hatch='' if i==0 else '///')
        for j,(n,p) in enumerate(zip(matrix[i],vals)):
            ax.text(p+1.4,pos[j],f'{n} ({p:.1f}%)',va='center',fontsize=7,clip_on=False)
            rows.append({'Level':level,'Pathogen':sp,'Direction':labels[j],'Count':int(n),'Denominator':int(total),'Percentage':p})
    ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlim(0,100); ax.set_xticks(np.arange(0,101,20))
    ax.set_xlabel('Proportion (%)',labelpad=3)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=4);ax.tick_params(axis='x',length=3)
    ax.set_title(level,loc='left',fontsize=9,pad=8,fontweight='bold')
    ax.text(-.35,1.10,panel,transform=ax.transAxes,fontweight='bold',fontsize=10,va='top')
fig.legend(handles=[Patch(facecolor='#DDDDDD',edgecolor='#333333',label='E. coli'),Patch(facecolor='#DDDDDD',edgecolor='#333333',hatch='///',label='K. pneumoniae')],loc='lower center',bbox_to_anchor=(.53,.025),ncol=2,frameon=False,fontsize=8)
name='Supplementary_Forecast_Direction_Summary'
for ext in ['jpg','svg']:
    target=out/f'{name}.{ext}'
    if target.exists(): raise FileExistsError(f'Will not overwrite {target}')
    fig.savefig(target,dpi=600,**({'pil_kwargs':{'quality':96,'subsampling':0}} if ext=='jpg' else {}))
plt.close(fig)
pd.DataFrame(rows).to_csv(out/'Forecast_direction_summary_source.tsv',sep='\t',index=False)
(out/'Forecast_direction_summary_provenance.txt').write_text(provenance+'\n',encoding='utf-8')
print(provenance+'\nOutput: '+str(out))
