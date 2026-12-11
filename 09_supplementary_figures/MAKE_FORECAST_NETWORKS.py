"""Create four species-specific ARG projection network panels from verified results.
Run on Windows: py -u MAKE_FORECAST_NETWORKS.py
Optional: --root "D:\\India AMR"
No model fitting, no changes to original files.
"""
import argparse
from pathlib import Path
from datetime import datetime
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as MplPath

P = argparse.ArgumentParser(description=__doc__)
P.add_argument('--root', type=Path, default=Path(r'D:\India AMR'))
args = P.parse_args()
ROOT = args.root
FINAL = ROOT / 'INDIA_AMR_FINAL_MANUSCRIPT'
STATS = FINAL / '06_STATISTICAL_RESULTS'
VALID = STATS / 'FINAL_VALIDATION'
KEY = ['Pathogen', 'ARG', 'Predictor']
SPECS = {'ECO': ('E. coli', 238, 50, (182,38,18)),
         'KPN': ('K. pneumoniae', 158, 27, (63,82,13))}
ORDER = ['Increasing','Decreasing','Constant','Increasing / Constant',
         'Decreasing / Constant','Mixed']
COLORS = dict(zip(ORDER,['#D55E00','#0072B2','#999999','#E69F00','#56B4E9','#CC79A7']))
DIRECTIONS = ['Increasing','Decreasing','Constant']
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
                     'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.unicode_minus':False,'savefig.facecolor':'white'})

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

def read(path, columns):
    check(path.is_file(), f'Missing input: {path}')
    df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    check(set(columns).issubset(df.columns), f'Missing columns in {path}: {set(columns)-set(df.columns)}')
    df = df[columns].copy()
    for c in columns:
        df[c] = df[c].str.strip()
        check(df[c].ne('').all(), f'Blank {c} in {path}')
    return df

def category(values):
    s = set(values)
    check(s and s.issubset(DIRECTIONS), f'Unexpected direction set: {s}')
    if len(s) == 1:
        return next(iter(s))
    if {'Increasing','Decreasing'}.issubset(s):
        return 'Mixed'
    return 'Increasing / Constant' if 'Increasing' in s else 'Decreasing / Constant'

def direction_summary(d):
    return {'Direction':category(d), 'Increasing':int((d=='Increasing').sum()),
            'Decreasing':int((d=='Decreasing').sum()), 'Constant':int((d=='Constant').sum()),
            'Relationships':len(d)}

F = read(VALID/'01_All_396_verified_median_forecasts.tsv', KEY+['ARG_Trend_95'])
check(len(F)==396 and not F.duplicated(KEY).any(), 'Expected 396 unique verified forecast relationships')
check(set(F.Pathogen)==set(SPECS), 'Unexpected species in verified forecast table')
check(set(F.ARG_Trend_95).issubset(DIRECTIONS), 'Unexpected direction label; no silent recoding permitted')
for sp, (_, n, ng, expected) in SPECS.items():
    s = F[F.Pathogen==sp]
    counts = tuple(int(s.ARG_Trend_95.eq(v).sum()) for v in DIRECTIONS)
    check(len(s)==n and s.ARG.nunique()==ng and counts==expected, f'{sp}: counts differ from final verified results')
registry = read(FINAL/'05_FIGURE_SOURCE_DATA'/'01_Indicator_source_registry.tsv',['Predictor','Domain']).drop_duplicates()
check(not registry.Predictor.duplicated().any(), 'Conflicting indicator domain mappings')
F = F.merge(registry, on='Predictor', how='left', validate='many_to_one')
check(F.Domain.notna().all(), 'At least one forecast indicator lacks domain mapping')
classes = read(STATS/'01_ARG_antibiotic_class_mapping.tsv',['Pathogen','ARG','Antibiotic_class']).drop_duplicates()
G = pd.DataFrame([{'Pathogen':sp,'ARG':gene,**direction_summary(d.ARG_Trend_95)}
                  for (sp,gene),d in F.groupby(['Pathogen','ARG'],sort=True)])
check(len(G)==77,'Expected 77 species-specific ARGs')
check(int(G.Direction.eq('Increasing').sum())==51 and int(G.Direction.eq('Decreasing').sum())==15 and int(G.Direction.eq('Mixed').sum())==4,
      'ARG-level classifications disagree with final verified summary')
C = G.merge(classes,on=['Pathogen','ARG'],how='left',validate='one_to_many')
check(C.Antibiotic_class.notna().all(),'At least one forecastable ARG lacks an antibiotic class')
D = pd.DataFrame([{'Pathogen':sp,'ARG':gene,'Hub':hub,**direction_summary(d.ARG_Trend_95)}
                  for (sp,gene,hub),d in F.groupby(['Pathogen','ARG','Domain'],sort=True)])
check(D.Relationships.sum()==396,'Domain aggregation changed total relationship count')
C = C.rename(columns={'Antibiotic_class':'Hub'})

base = ROOT/'Lancet final version'/'11_Supplementary_Forecast_Networks'
OUT = base if not base.exists() else base / datetime.now().strftime('Run_%Y%m%d_%H%M%S_%f')
OUT.mkdir(parents=True, exist_ok=False)
G.to_csv(OUT/'01_ARG_direction_summary.tsv',sep='\t',index=False)
F.to_csv(OUT/'02_Verified_relationships_with_domains.tsv',sep='\t',index=False)
D.to_csv(OUT/'03_Indicator_domain_edges.tsv',sep='\t',index=False)
C.to_csv(OUT/'04_Antibiotic_class_edges.tsv',sep='\t',index=False)
summary = G.groupby(['Pathogen','Direction']).size().rename('ARGs').reset_index()
summary.to_csv(OUT/'05_ARG_direction_counts.tsv',sep='\t',index=False)

# Separate hub and ARG rings; order ARGs by their primary hub to limit crossings.
def draw(sp, edges, domain, letter, name):
    e = edges[edges.Pathogen==sp].copy()
    g = G[G.Pathogen==sp].copy().set_index('ARG')
    degree = e.groupby('Hub').ARG.nunique().sort_values(ascending=False)
    hubs = list(degree.index)
    check(len(hubs)>0,'No network hubs')
    hp = {h:np.array([.50*np.cos(t),.50*np.sin(t)]) for h,t in zip(hubs,np.linspace(np.pi/2,np.pi/2-2*np.pi,len(hubs),endpoint=False))}
    rank = {h:i for i,h in enumerate(hubs)}
    primary = {}
    for gene, d in e.groupby('ARG'):
        d = d.assign(_rank=d.Hub.map(rank))
        d = d.sort_values(['Relationships','_rank'] if domain else ['_rank'],ascending=[False,True] if domain else [True])
        primary[gene] = rank[d.Hub.iloc[0]]
    genes = sorted(g.index,key=lambda x:(primary[x],x.casefold()))
    angles = dict(zip(genes,np.linspace(np.pi/2,np.pi/2-2*np.pi,len(genes),endpoint=False)))
    gp = {gene:1.02*np.array([np.cos(t),np.sin(t)]) for gene,t in angles.items()}
    fig,ax = plt.subplots(figsize=(190/25.4,195/25.4))
    fig.subplots_adjust(left=.025,right=.975,top=.88,bottom=.20)
    ax.set_aspect('equal'); ax.set_xlim(-1.68,1.68); ax.set_ylim(-1.59,1.59); ax.axis('off')
    for row in e.itertuples(index=False):
        p,q = hp[row.Hub],gp[row.ARG]
        # Quadratic curve bends slightly around the centre, without implying causality.
        mid=(p+q)/2
        delta=q-p
        control=mid+.10*np.array([-delta[1],delta[0]])
        path=MplPath([p,control,q],[MplPath.MOVETO,MplPath.CURVE3,MplPath.CURVE3])
        width=.35+.30*np.sqrt(row.Relationships) if domain else .65
        ax.add_patch(PathPatch(path,facecolor='none',edgecolor=COLORS[row.Direction],linewidth=width,alpha=.52,zorder=1))
    for hub,xy in hp.items():
        radius=.065+.058*np.sqrt(degree[hub]/degree.max())
        ax.add_patch(Circle(xy,radius,facecolor='#D9DDDF',edgecolor='#596269',linewidth=.8,zorder=3))
        label='\n'.join(textwrap.wrap(str(hub).replace('_',' ').title(),width=16))
        ax.text(*xy,label,ha='center',va='center',fontsize=7.3,fontweight='medium',zorder=4,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.78,pad=1.1))
    for gene,xy in gp.items():
        t=angles[gene]
        ax.scatter(*xy,s=24,c=COLORS[g.loc[gene,'Direction']],edgecolors='#414141',linewidths=.35,zorder=5)
        ux,uy=np.cos(t),np.sin(t)
        rotation=np.degrees(t)%360
        left=ux<0
        if left: rotation=(rotation+180)%360
        ax.text(1.085*ux,1.085*uy,gene,rotation=rotation,rotation_mode='anchor',
                ha='right' if left else 'left',va='center',fontsize=7.5,fontstyle='italic',zorder=6,clip_on=False)
    fig.text(.035,.96,letter,fontsize=11,fontweight='bold',va='top')
    fig.text(.5,.955,SPECS[sp][0],ha='center',va='top',fontstyle='italic',fontsize=11,fontweight='bold')
    fig.text(.5,.916,('Indicator domains and ARGs' if domain else 'Antibiotic classes and ARGs')+
             ' | 2026–2050',ha='center',va='top',fontsize=9)
    fig.text(.5,.885,f'{len(g)} ARGs; {len(hubs)} hubs; {len(e)} edges',ha='center',va='top',fontsize=8)
    handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=COLORS[k],markeredgecolor='#414141',
                    markeredgewidth=.4,markersize=5,label=k) for k in ORDER]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.092),ncol=3,frameon=False,fontsize=8,
               title='ARG projection direction (median trajectories)',title_fontsize=8,columnspacing=1.2)
    if domain:
        maxn=int(e.Relationships.max()); sizes=sorted(set([1,min(5,maxn),maxn]))
        widths=[Line2D([0],[0],color='#777777',linewidth=.35+.30*np.sqrt(n),label=str(n)) for n in sizes]
        fig.legend(handles=widths,loc='lower center',bbox_to_anchor=(.5,.037),ncol=len(sizes),frameon=False,
                   title='Number of linked indicators (edge width)',title_fontsize=8,fontsize=8)
        note='Edge colours: directions within each indicator domain; node colours: all linked indicators.'
    else:
        note='Edge and node colours: direction across all linked indicators; edges indicate class membership.'
    fig.text(.5,.02 if domain else .052,note,ha='center',fontsize=7,wrap=True)
    for ext in ['jpg','pdf','svg']:
        kwargs={'dpi':600,'pil_kwargs':{'quality':96,'subsampling':0}} if ext=='jpg' else {}
        fig.savefig(OUT/f'{name}.{ext}',**kwargs)
    plt.close(fig)
    print(f'{letter} | {sp} | {len(g)} ARGs | {len(hubs)} hubs | {len(e)} edges')

for sp,edges,domain,letter,name in [
    ('ECO',D,True,'A','Network_A_ECO_Indicator_Domains'),
    ('KPN',D,True,'B','Network_B_KPN_Indicator_Domains'),
    ('ECO',C,False,'C','Network_C_ECO_Antibiotic_Classes'),
    ('KPN',C,False,'D','Network_D_KPN_Antibiotic_Classes')]:
    draw(sp,edges,domain,letter,name)

(OUT/'06_Network_figure_legend.txt').write_text(
    'Projected ARG prevalence networks for Escherichia coli and Klebsiella pneumoniae in India, 2026–2050. '
    'A–B, networks linking species-specific ARGs to domains of their associated forecastable indicators. '
    'Edge width represents the number of distinct predictors for that ARG within the connected domain; edge colour describes the direction set of those ARG trajectories. '
    'C–D, networks linking ARGs to their annotated antibiotic classes, with multiclass ARGs connected to every recorded class. '
    'In all panels, ARG node colour describes the set of forecast directions across all associated predictors, and hub size reflects the number of linked ARGs. '
    'Increasing and decreasing refer to the direction of verified median endpoints; constant denotes an exactly constant median trajectory. '
    'Mixed denotes the presence of both increasing and decreasing trajectories, with or without constant trajectories. '
    'Edges are descriptive associations or class memberships and do not imply causal effects, statistical significance of the forecast direction, or independent model evidence. '
    'Visual framework adapted from Baker et al., Nature Communications (2026), doi:10.1038/s41467-026-78346-7.\n',encoding='utf-8')
print('\nARG-level classifications:\n'+summary.to_string(index=False))
print('\nAll four networks exported as 600 dpi JPEG, PDF and SVG.\nOutput: '+str(OUT))
