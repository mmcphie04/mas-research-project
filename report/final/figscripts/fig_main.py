"""Main-text figures, regenerated solely from committed summary data.

Run from any directory: python figscripts/fig_main.py
Intervals are the saved question-bootstrap intervals, not recomputed intervals.
No model inference or new experimental estimates are performed here.
"""
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from style import C, load, load_csv, save, plt, err, xgrid, ygrid


def design():
    fig, ax = plt.subplots(figsize=(6.5, 2.25))
    ax.set(xlim=(0, 10), ylim=(-.18, 4.1)); ax.axis('off')
    def box(x, y, w, h, title, detail, color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',
                     facecolor='white',edgecolor=color,linewidth=1.1))
        ax.text(x+w/2,y+h*.68,title,ha='center',va='center',weight='bold',fontsize=9,color=color)
        ax.text(x+w/2,y+h*.30,detail,ha='center',va='center',fontsize=8)
    box(.1,1.4,2.15,1.1,'Initial answers','Separate conversations',C['ink2'])
    for y, title, detail, color in [(2.9,'Debate','Read peers, then revise',C['debate']),
                                  (1.45,'More answers','New independent attempts',C['independent']),
                                  (0,'Chooser','Compare distinct solutions',C['qwen_t'])]:
        box(3.2,y,3.0,1.0,title,detail,color)
        ax.annotate('',(3.1,y+.5),(2.33,1.95),arrowprops=dict(arrowstyle='->',color=C['axis'],lw=1.1))
        ax.annotate('',(7.1,y+.5),(6.3,y+.5),arrowprops=dict(arrowstyle='->',color=color,lw=1.1))
    ax.text(7.3,3.4,'Vote over revised answers\nor select using probe scores',va='center',fontsize=8.3)
    ax.text(7.3,1.95,'Vote over the enlarged pool',va='center',fontsize=8.3)
    ax.text(7.3,.5,'Return the chosen answer',va='center',fontsize=8.3)
    save(fig,'fig_design')


def selection_overview():
    pr, ex = load('primary.json'), load('exploratory.json')
    cost=pr['cost']; per=cost['round0_stage_s_total']/cost['conditions']['pool']['responses']
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.75),gridspec_kw={'wspace':.38})
    ax=axs[0]; ks=list(range(3,11)); ds=[pr['independent_curve'][str(k)] for k in ks]
    ax.plot([k*per for k in ks],[d['mean']*100 for d in ds],'-o',ms=3,color=C['independent'],label='Independent vote')
    ax.fill_between([k*per for k in ks],[d['ci95'][0]*100 for d in ds],[d['ci95'][1]*100 for d in ds],alpha=.12,color=C['independent'])
    for cond,col,k in [('debate3','debate',3),('structured3','structured',3),('debate5','debate',5),('structured5','structured',5)]:
        cc=cost['conditions'][cond]
        sec=k*per+k*(cc['generation_s']+cc['extraction_s'])/cc['revisions']
        m,e=err(ex['1_coverage_vs_selection']['debate'][cond]['plurality_after'],100)
        ax.errorbar(sec,m,yerr=e,fmt='o' if k==3 else 's',color=C[col],ms=5,lw=.9)
    ax.set(xlim=(10,90),ylim=(55,78),xlabel='GPU-seconds per question',ylabel='Panel accuracy (%)')
    ax.set_title('(a) Debate and sampling',loc='left'); ygrid(ax)
    ax.legend(handles=[Line2D([],[],color=C['independent'],label='Independent vote'),
                       Line2D([],[],color=C['debate'],marker='o',ls='',label='Debate'),
                       Line2D([],[],color=C['structured'],marker='o',ls='',label='Structured')],fontsize=7,loc='lower left')
    ax.text(.98,.98,'● 3 agents   ■ 5 agents',transform=ax.transAxes,ha='right',va='top',fontsize=6.9,color=C['ink2'])
    ax=axs[1]; cov=ex['1_coverage_vs_selection']['pool']; vc=ex['3_correlated_errors']['voting_curve_vs_independent']
    for label,col,ds in [('At least one correct',C['ink2'],[cov[str(k)]['coverage'] for k in ks]),
                         ('Vote correct',C['independent'],[vc[str(k)]['observed'] for k in ks])]:
        ax.plot(ks,[d['mean']*100 for d in ds],'-o',ms=3,color=col,label=label)
        ax.fill_between(ks,[d['lo']*100 for d in ds],[d['hi']*100 for d in ds],alpha=.12,color=col)
    ax.set(xlim=(2.7,10.3),ylim=(55,90),xticks=[3,5,7,10],xlabel='Number of independent answers',ylabel='Questions (%)')
    ax.set_title('(b) Coverage outpaces selection',loc='left'); ygrid(ax); ax.legend(fontsize=7,loc='lower right')
    save(fig,'fig_selection_overview')


def confidence_selection():
    d=load('selection_signals.json')['within_question']
    sets=[('pool first 10','10 independent answers','independent'),('debate3 post-debate','Debate, 3 agents','debate'),('structured3 post-debate','Structured, 3 agents','structured')]
    specs=[('iii_verbalized_confidence','(a) Stated confidence'),('ii_response_logprob_mean','(b) Token log-probability')]
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.05),sharey=True,gridspec_kw={'wspace':.15})
    for ax,(key,title) in zip(axs,specs):
        for i,(s,label,col) in enumerate(sets):
            for offset,metric,hollow in [(-.14,'ordinary_auroc_all_states',True),(.14,'within_question',False)]:
                m,e=err(d[s][key][metric]); ax.errorbar(m,i+offset,xerr=e,fmt='o',ms=5,lw=.8,color=C[col],mfc='white' if hollow else C[col])
        ax.axvline(.5,color=C['ink2'],ls='--',lw=.8); ax.set(xlim=(.35,.92),xlabel='AUROC (0.5 = chance)');xgrid(ax);ax.set_title(title,loc='left')
    axs[0].set_yticks(range(3),[x[1] for x in sets]);axs[0].invert_yaxis()
    fig.legend(handles=[Line2D([],[],color=C['ink2'],marker='o',mfc='white',ls='',label='Across questions'),Line2D([],[],color=C['ink2'],marker='o',ls='',label='Within questions')],ncol=2,loc='upper center',bbox_to_anchor=(.6,1.18),fontsize=7.5)
    save(fig,'fig_confidence_selection')


def prediction_curves():
    rows=[r for r in load_csv('curves.csv') if r['pool']=='pooled' and r['metric']=='is_eventual' and r['variant']=='standard' and r['subset']=='changed']
    cv=load('expb_panel_effect.json')['thinking_curve_intervals']
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.6),gridspec_kw={'wspace':.4})
    for cond,col,label in [('debate','debate','Debate'),('self_reconsider','alone','Reconsideration')]:
        rs=sorted([r for r in rows if r['condition']==cond],key=lambda r:float(r['fraction']))
        x=[100*float(r['fraction']) for r in rs]
        axs[0].plot(x,[100*float(r['est']) for r in rs],'-o',color=C[col],ms=3,label=label)
        axs[0].fill_between(x,[100*float(r['lo']) for r in rs],[100*float(r['hi']) for r in rs],color=C[col],alpha=.12)
        q=cv['qwen_t '+('alone' if cond=='self_reconsider' else cond)+' changed']; x=q['fractions'];ds=q['p_final_answer']
        axs[1].plot(x,[100*d['mean'] for d in ds],'-o',color=C[col],ms=3)
        axs[1].fill_between(x,[100*d['lo'] for d in ds],[100*d['hi'] for d in ds],color=C[col],alpha=.12)
    axs[0].set(title='(a) Gemma: changed answers',xlabel='Visible rationale included (%)',ylabel='Readout matches eventual answer (%)')
    axs[1].set(title='(b) Qwen-thinking: changed answers',xlabel='Thinking trace included (%)',ylabel='Mean probability of eventual answer (%)')
    for ax in axs: ax.set(xlim=(-3,103),ylim=(0,103),xticks=[0,25,50,75,100]);ygrid(ax)
    axs[0].legend(loc='lower right',fontsize=7.5); save(fig,'fig_prediction_curves')


def chooser_comparison():
    h=load('expa_results.json')['heldout']
    arms=[('A2_10','Qwen-thinking selects 10 Qwen','qwen_t'),('A3','Qwen-thinking selects mixed 10','qwen_t'),('A1_qt5','Qwen-thinking selects own 5','qwen_t'),('A1_qnt5','Qwen selects own 5','qwen_nt'),('A1_g5','Gemma selects own 5','gemma')]
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.6),sharey=True,gridspec_kw={'wspace':.12})
    for ax,key,title in zip(axs,['P1_minus_pool_plurality','P2_minus_sc_matched_seconds'],['(a) Over the candidate vote','(b) Over own voting, equal time']):
        for i,(arm,label,col) in enumerate(arms):
            m,e=err(h[arm][key],100);ax.errorbar(m,i,xerr=e,fmt='o',ms=5,color=C[col],lw=1)
        ax.axvline(0,color=C['ink2'],lw=.8); ax.set(xlim=(-5.5,6),xlabel='Accuracy gain (points)',title=title);xgrid(ax)
    axs[0].set_yticks(range(len(arms)),[a[1] for a in arms]);axs[0].invert_yaxis();save(fig,'fig_chooser_comparison')


def compute_frontier():
    r=load('expa_results.json');sc=r['self_consistency_heldout'];h=r['heldout'];ad=load('expa_adaptive.json')['arms']['A2_10']['sweep']
    fig,ax=plt.subplots(figsize=(6.5,3.0))
    for key,label in [('gemma','Gemma voting'),('qwen_nt','Qwen voting'),('qwen_t','Qwen-thinking voting')]:
        s=sc[key]; ax.plot([n*s['seconds_per_sample'] for n in s['n']],[100*a for a in s['accuracy']],'.-',color=C[key],label=label,ms=4)
    ts=sorted(ad,key=int);ax.plot([ad[t]['mean_gpu_seconds'] for t in ts],[100*ad[t]['accuracy']['mean'] for t in ts],'--',color=C['qwen_t'],lw=1.2,label='Chooser only for close votes')
    pts=[('A2_10','Select 10 Qwen',(2.5,67.7),'s'),('A3','Select mixed 10',(5.2,69.7),'D'),('A1_qt5','Select own 5',(1.35,74.9),'o')]
    for key,label,xytext,mk in pts:
        x=h[key]['mean_cost']['seconds'];m,e=err(h[key]['accuracy'],100)
        ax.errorbar(x,m,yerr=e,fmt=mk,ms=6,color=C['qwen_t'],mfc='white' if mk=='o' else C['qwen_t'],lw=.9)
        ax.annotate(label,(x,m),xytext=xytext,fontsize=7.6,arrowprops=dict(arrowstyle='-',lw=.6,color=C['axis']),color=C['qwen_t'])
    f=load('expa_followup_qt10.json')['heldout'];m,e=err(f['accuracy'],100);x=f['mean_cost']['seconds']
    ax.errorbar(x,m,yerr=e,fmt='o',ms=6,mfc='white',color=C['qwen_t'],lw=.9)
    ax.annotate('Select own 10\n(follow-up)',(x,m),xytext=(8,73.4),fontsize=7.3,color=C['qwen_t'],arrowprops=dict(arrowstyle='-',lw=.6,color=C['axis']))
    ax.set(xscale='log',xlim=(.04,12),ylim=(57,77.7),xlabel='GPU-seconds per question (log scale)',ylabel='Accuracy (%)');ygrid(ax)
    ax.legend(loc='lower right',fontsize=7.2,ncol=2,columnspacing=1);save(fig,'fig_compute_frontier')


def probe_comparison():
    v={m:load(f'expb_probe_v2_{m}.json') for m in ['qwen_nt','qwen_t']}
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.5),sharey=True,gridspec_kw={'wspace':.2})
    keys=[('output','Output features',C['light']),('output+peer','Output + peer features',C['neutral']),('auto','Activation probe',C['qwen_t'])]
    for ax,tgt,title in zip(axs,['correctness','helpful_harmful'],['(a) Correct vs. incorrect','(b) Helpful vs. harmful revision']):
        for i,m in enumerate(['qwen_nt','qwen_t']):
            t=v[m]['targets'][tgt]
            for j,(k,lab,col) in enumerate(keys):
                d=(t['auto'] if k=='auto' else t['baselines'][k])['within_question_auroc'];mean,e=err(d)
                ax.errorbar(i+(j-1)*.2,mean,yerr=e,fmt='o',color=col,ms=5,lw=1.2)
        ax.axhline(.5,ls='--',lw=.8,color=C['ink2']);ax.set(xticks=[0,1],xticklabels=['Thinking off','Thinking on'],ylim=(.4,.76),xlim=(-.45,1.45),title=title);ygrid(ax)
    axs[0].set_ylabel('Within-question AUROC')
    fig.legend(handles=[Line2D([],[],marker='o',color=c,ls='',label=l) for _,l,c in keys],loc='upper center',bbox_to_anchor=(.5,1.12),ncol=3,fontsize=7.4)
    save(fig,'fig_probe_comparison')


def panel_selection():
    d=load('expb_probe_v2_qwen_t.json')['panels']['debate']['minus_b_finals']
    rows=[('f_conf_vote','Weight votes by stated confidence','neutral'),('c_answer_level:baseline_correctness','Select by mean output-model score','neutral'),('d_weighted:probe_correctness','Weight votes by probe score','qwen_t'),('e_gate:probe_correctness','Accept revisions above panel median','qwen_t'),('c_answer_level:probe_correctness','Select by mean probe score','qwen_t')]
    fig,ax=plt.subplots(figsize=(6.5,2.4))
    for i,(key,label,col) in enumerate(rows):
        m,e=err(d[key],100);ax.errorbar(m,i,xerr=e,fmt='o',color=C[col],ms=5,lw=1.1)
    ax.axvline(0,lw=.8,color=C['ink2']);ax.set_yticks(range(len(rows)),[r[1] for r in rows]);ax.invert_yaxis()
    ax.set(xlim=(-3,10),xlabel='Accuracy gain over the final debate vote (points)');xgrid(ax);save(fig,'fig_panel_selection')


if __name__=='__main__':
    design(); selection_overview(); confidence_selection(); prediction_curves()
    chooser_comparison(); compute_frontier(); probe_comparison(); panel_selection()
