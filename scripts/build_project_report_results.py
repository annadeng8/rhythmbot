"""Build shared-project IEEE tables/figures from committed experiment artifacts.
No simulation or model fitting. Configurations and historical cohorts stay separate.
"""
from pathlib import Path
import json, hashlib, statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf/rhythmbot-ieee-source'
manifest={}
def read(path):
 p=ROOT/path
 manifest[str(path)]=hashlib.sha256(p.read_bytes()).hexdigest()
 return json.loads(p.read_text())
def metrics(folder,policy,detector,charts,notes):
 files=sorted((ROOT/folder/policy/detector).glob('*.json'))
 assert len(files)==charts,(folder,policy,len(files))
 rs=[read(p.relative_to(ROOT)) for p in files]
 assert all(not r.get('run_error') and not r.get('load_error') for r in rs)
 ns=[n for r in rs for n in r['notes']]
 assert len(ns)==notes,(folder,len(ns))
 assert all(isinstance(n['completed'],bool) for n in ns)
 return dict(charts=charts,notes=notes,completed=sum(n['completed'] for n in ns),
  completion=sum(n['completed'] for n in ns)/notes,
  by_kind={k:dict(n=sum(n['kind']==k for n in ns),completed=sum(n['kind']==k and n['completed'] for n in ns)) for k in ['tap','hold','slide']})
def tex_table(name,caption,columns,header,rows,label,wide=False):
 env='table*' if wide else 'table'
 text='\\begin{'+env+'}[!t]\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\centering\\small\n\\begin{tabular}{'+columns+'}\n\\toprule\n'+header+r'\\'+'\n\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\n\\end{tabular}\n\\end{'+env+'}\n'
 (OUT/'tables'/f'{name}.tex').write_text(text)
def pct(x):return f'{100*x:.1f}'
def mean_sd(rs):
 v=[r['completion']*100 for r in rs]
 return (f'${statistics.mean(v):.1f}\\pm{statistics.stdev(v):.1f}$' if len(v)>1 else f'{v[0]:.1f}')
old=read(Path('results/remaining-study-v1/summary.json'))
base=read(Path('results/yifan-final-v1/summary.json'))['rows']
ft=read(Path('results/sekai-finetune-v1/summary.json'))
merged=read(Path('results/slide-path-v1/sekai-camera/summary.json'))
policies=[('classical','Classical'),('cap-v0','CAP initial'),('cap-v1','CAP feedback 1'),('cap-v2','CAP feedback 2'),('bc-mlp','MLP BC'),('bc-diffusion','Diffusion BC')]
def group(rows,p,**filters):
 rs=[r for r in rows if (r['policy']==p or r['policy'].startswith(p+'-s')) and all(r[k]==v for k,v in filters.items())]
 assert len(rs)==(3 if p.startswith('bc-') else 1),(p,filters,len(rs))
 assert all(r['notes']==323 and r['charts']==11 for r in rs)
 return rs
single=[]
a=read(Path('results/eval-v3-cap/summary.json'))
b=read(Path('results/slide-path-v1/single-arm-zigzag-merge/summary.json'))
for p,label in [('classical','Classical'),('cap-policy_v1','CAP self-test'),('cap-policy_v7','CAP feedback')]:
 row={'policy':p,'label':label}
 for key,folder,summary in [('original','results/eval-v3-cap',a),('adapted','results/slide-path-v1/single-arm-zigzag-merge',b)]:
  m=metrics(Path(folder),p,'torch',24,1810)
  s=summary[f'{p}|torch|heldout (all)']; assert m['completed']==s['completed']
  m['song_completion']=summary[f'{p}|torch|heldout-song']['completion']
  m['slide_completion']=m['by_kind']['slide']['completed']/m['by_kind']['slide']['n']
  row[key]=m
 assert row['original']['by_kind']['slide']['n']==57 and row['adapted']['by_kind']['slide']['n']==57
 single.append(row)
singleoracle=metrics(Path('results/eval-v3'),'classical','oracle',24,1810)
rows=[]
for r in single:
 x,y=r['original'],r['adapted']
 rows.append(r['label']+' & '+' & '.join(pct(v) for v in [x['completion'],y['completion'],x['slide_completion'],y['slide_completion'],x['song_completion'],y['song_completion']])+r'\\')
tex_table('single-arm',r'We compare our single-arm controllers before and after plain-screen zigzag adaptation plus path merging. Each full set has 24 charts, 1,810 notes and 57 slides; the unseen-song subset has 1,106 notes. Before: original neural detector with replacement tracking. After: zigzag-adapted detector with merged tracking. Values are completion percentages. These CAP programs are distinct from our dual-stylus CAP chain.', 'lrrrrrr',r'Controller & All: before & All: after & Slides: before & Slides: after & Song: before & Song: after',rows,'tab:single',True)
g=[]
for label,folder,det in [('Oracle','gripper-2arm-final-charts','oracle'),('Original / replace','slide-path-v1/gripper-2arm-v7-replace','torch'),('Original / merge','slide-path-v1/gripper-2arm-v7-merge','torch'),('Zigzag / replace','slide-path-v1/gripper-2arm-zigzag-replace','torch'),('Zigzag / merge','slide-path-v1/gripper-2arm-zigzag-merge','torch')]:
 g.append(dict(label=label,**metrics(Path('results')/folder,'classical',det,11,323)))
rows=[r['label']+' & '+pct(r['completion'])+' & '+str(r['by_kind']['slide']['completed'])+'/16'+r'\\' for r in g]
tex_table('gripper',r'We isolate model and tracker changes with classical control in our two-gripper, plain-screen setup. All rows complete 291/291 taps and 16/16 holds. Four fingertip contacts are available; this is not the two-stylus camera configuration.','lrr',r'Input / tracker & All (\%) & Slides',rows,'tab:gripper')
rows=[]
for p,label in policies:
 rows.append(label+' & '+' & '.join(mean_sd(group(base,p,phase='test',split='all',condition=c)) for c in ['oracle','screen','camera'])+r'\\')
tex_table('baseline',r'We compare controllers in our frozen two-stylus study: 11 charts, 323 notes. Completion is in percent; BC values are mean $\pm$ sample SD across three training seeds. All observation columns share the stylus configuration.','lrrr','Controller & Oracle & Screen & Camera',rows,'tab:base')
vision=[]; rows=[]
for p,label in policies:
 row=dict(policy=p,label=label)
 for det in ['concert','concert-torch']:
  rs=group(old,p,phase='compare',detector=det)
  row[det]=dict(mean=statistics.mean(r['completion'] for r in rs),sd=statistics.stdev(r['completion'] for r in rs) if len(rs)>1 else 0)
 vals=[mean_sd(group(old,p,phase='compare',detector=d)) for d in ['concert','concert-torch']]
 for key,source in [('adapted',ft),('merged',merged)]:
  found=[r for r in source if r['policy']==p and r['detector']=='v7-fine-tuned']
  row[key]=found[0]['completed']/found[0]['notes'] if found else None
  if found: assert len(found)==1 and found[0]['notes']==323 and found[0]['charts']==11
  vals.append(pct(row[key]) if found else 'Not run')
 rows.append(label+' & '+' & '.join(vals)+r'\\');vision.append(row)
tex_table('vision',r'We compare perception variants in our dual-stylus camera environment at $960\times720$. Frozen: original neural detector. Adapted: camera-fine-tuned detector. Merged: adapted detector plus path merging. All values are completion percentages; BC reports three-seed mean $\pm$ sample SD. Later columns are follow-up evaluations on reused charts, not fresh holdouts. The frozen CAP feedback-2 value is 180/323; its later rerun was 181/323.','lrrrr','Controller & Color/shape & Frozen neural & Adapted & Merged',rows,'tab:vision',True)
live=[];rows=[]
for p,label in policies[-2:]:
 rs=group(old,p,phase='live',detector='concert')
 r=dict(label=label,completion=statistics.mean(x['completion'] for x in rs),wall_per_sim=statistics.mean(x['wall_per_sim'] for x in rs),passes=sum(x['realtime_pass_runs'] for x in rs),maxlag=max(x['max_lag_seconds'] for x in rs));live.append(r)
 rows.append(f"{label} & {100*r['completion']:.1f} & {r['wall_per_sim']:.3f} & {r['passes']}/33"+r'\\')
tex_table('timing',r'We measure sequential live BC on Apple M5 with two styluses, $640\times480$ color/shape camera vision and Meshcat publishing. A pass requires maximum accumulated lag $\leq33.3$ ms. Startup and browser latency are excluded. These measurements precede the latest tracker changes.','lrrr',r'Controller & Complete (\%) & Wall / sim & Lag passes',rows,'tab:timing')
tex_table('setups',r'We distinguish the three evaluated configurations. Single-arm scores are not directly comparable with dual-arm scores: chart sets, contact capacities and visual inputs differ. The two dual-arm configurations share the 11 charts but change both end effectors and observation/rendering conditions.', 'llll', 'Setup & Contacts & Visual input & Test set', [r'Single arm & Two fingertips & Plain game RGB & 24 charts / 1,810 notes\\',r'Two grippers & Four fingertips & Plain game RGB & 11 charts / 323 notes\\',r'Two styluses & One tip per arm & Sekai screen or camera RGB & 11 charts / 323 notes\\'], 'tab:setups',True)
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'pdf.fonttype':42})
colors=['#777777','#2878a0','#d18c28','#4e9562']
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained');x=np.arange(3)
for ax,key,title in zip(axs,['completion','slide_completion'],['Single arm: all notes','Single arm: slides']):
 for j,(variant,label) in enumerate([('original','Original + replace'),('adapted','Zigzag-adapted + merge')]):
  ax.bar(x+(j-.5)*.34,[100*r[variant][key] for r in single],.33,color=colors[j],label=label)
 ax.set(xticks=x,xticklabels=['Classical','CAP\nself-test','CAP\nfeedback'],ylim=(0,105),ylabel='Completion (%)',title=title)
 ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axs[0].legend(fontsize=8,loc='lower left')
fig.savefig(OUT/'assets/single-arm-results.pdf');fig.savefig(OUT/'assets/single-arm-results.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(3.4,2.5),layout='constrained')
ax.bar(np.arange(4),[r['by_kind']['slide']['completed'] for r in g[1:]],color=[colors[0],colors[0],colors[1],colors[1]])
ax.axhline(g[0]['by_kind']['slide']['completed'],linestyle='--',color='black',linewidth=1,label='Oracle reference (14/16)')
ax.set(xticks=np.arange(4),xticklabels=['Original\nreplace','Original\nmerge','Zigzag\nreplace','Zigzag\nmerge'],ylim=(0,16.8),yticks=[0,4,8,12,16],ylabel='Completed slides / 16')
ax.tick_params(axis='x',labelsize=8);ax.legend(fontsize=8,loc='upper left');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.savefig(OUT/'assets/gripper-slides.pdf');fig.savefig(OUT/'assets/gripper-slides.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,3.3),layout='constrained');x=np.arange(6)
for j,(key,label) in enumerate([('concert','Color/shape'),('concert-torch','Frozen neural'),('adapted','Camera-adapted'),('merged','Adapted + merge')]):
 vals=[r[key]['mean'] if isinstance(r[key],dict) else r[key] for r in vision]
 errs=[r[key]['sd'] if isinstance(r[key],dict) else 0 for r in vision]
 ids=[i for i,v in enumerate(vals) if v is not None]
 ax.bar(x[ids]+(j-1.5)*.2,[100*vals[i] for i in ids],.19,yerr=[100*errs[i] for i in ids],capsize=2,color=colors[j],label=label)
ax.set(xticks=x,xticklabels=['Classical','CAP\ninitial','CAP\nfeedback 1','CAP\nfeedback 2','MLP BC','Diffusion BC'],ylim=(0,112),ylabel='Completed notes (%)')
for i in [4,5]:ax.text(i+.22,5,'Not run',ha='center',va='bottom',rotation=90,fontsize=7)
ax.legend(ncol=4,fontsize=8,loc='upper center');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.savefig(OUT/'assets/camera-results.pdf');fig.savefig(OUT/'assets/camera-results.png',dpi=180);plt.close(fig)
(OUT/'data/project-results.json').write_text(json.dumps(dict(single_arm=single,single_arm_oracle=singleoracle,gripper=g,stylus_vision=vision,live=live),indent=2)+'\n')
(OUT/'data/provenance.json').write_text(json.dumps(dict(source_files=len(manifest),sha256=manifest,notes='Raw single-arm and gripper runs checked against expected chart/note counts. Frozen and follow-up cohorts remain separate. No new experiments.'),indent=2)+'\n')
print('Verified inputs:',len(manifest),'files; generated six result tables and three figures.')
