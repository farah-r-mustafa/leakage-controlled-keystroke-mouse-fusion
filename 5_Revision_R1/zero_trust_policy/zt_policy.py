"""Zero Trust continuous-verification policy analysis on frozen Stage 4B test claims.
No retraining, recalibration or threshold change: each window decision is the frozen
prediction at the per-user validation-EER threshold. Time-based policy P_T requests
step-up re-authentication when an unbroken run of rejected windows spans at least T s
(T = 0, 10, 30, 60). Usage: python zt_policy.py <path/to/evaluated_test_claims/>"""
import pandas as pd, numpy as np, sys, json
B=sys.argv[1] if len(sys.argv)>1 else 'evaluated_test_claims/'
rng=np.random.default_rng(2026)
def streams(d, genuine):
    d=d[d.is_genuine==genuine].sort_values('window_end_epoch')
    keys=['claimed_user_id','session_id'] if genuine else ['claimed_user_id','actual_user_id','session_id']
    return d.groupby(keys,sort=False)
def run(d,k):
    rows=[]
    # genuine
    for key,g in streams(d,1):
        p=g.prediction.values; t0=g.window_start_epoch.values[0]; dur=max(g.window_end_epoch.values[-1]-t0,1.0)
        ts=g.window_start_epoch.values; te=g.window_end_epoch.values
        rs=None; n=0
        for x,a,e in zip(p,ts,te):
            if x==0:
                rs = a if rs is None else rs
                if e-rs>=k: n+=1; rs=None
            else: rs=None
        rows.append(dict(user=key[0],kind='gen',steps=n,dur=dur))
    for key,g in streams(d,0):
        p=g.prediction.values; t0=g.window_start_epoch.values[0]; te=g.window_end_epoch.values
        ts=g.window_start_epoch.values
        rs=None; det=np.nan
        for x,a,e in zip(p,ts,te):
            if x==0:
                rs = a if rs is None else rs
                if e-rs>=k: det=e-t0; break
            else: rs=None
        rows.append(dict(user=key[0],kind='imp',det=det,dur=te[-1]-t0))
    r=pd.DataFrame(rows)
    per=[]
    for u,g in r.groupby('user'):
        G=g[g.kind=='gen']; I=g[g.kind=='imp']
        per.append(dict(user=u,
          stepups_per_hour=G.steps.sum()/(G.dur.sum()/3600),
          gen_sessions_with_stepup=100*(G.steps>0).mean(),
          detected=100*I.det.notna().mean(),
          det_60=100*(I.det<=60).mean(),
          median_ttd=np.nanmedian(I.det) if I.det.notna().any() else np.nan,
          n_imp=len(I),n_gen=len(G)))
    return pd.DataFrame(per)
def ci(x):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    bs=[np.mean(rng.choice(x,len(x))) for _ in range(10000)]
    return np.mean(x),np.percentile(bs,2.5),np.percentile(bs,97.5)
out=[]
for coh,m in [('keyboard','random_forest'),('keyboard','cnn_bilstm'),('multimodal_any','random_forest'),('multimodal_any','cnn_bilstm')]:
    d=pd.read_csv(B+f'{coh}/{m}/realistic_all_impostor/test_claim_evaluation.csv',
        usecols=['claimed_user_id','actual_user_id','session_id','is_genuine','prediction','window_start_epoch','window_end_epoch'])
    for k in [0,10,30,60]:
        P=run(d,k)
        rec=dict(cohort=coh,model=m,k=k,users=len(P),imp_streams=int(P.n_imp.sum()),gen_sessions=int(P.n_gen.sum()))
        for c in ['detected','det_60','median_ttd','stepups_per_hour','gen_sessions_with_stepup']:
            mu,lo,hi=ci(P[c]); rec[c]=round(mu,2); rec[c+'_lo']=round(lo,2); rec[c+'_hi']=round(hi,2)
        out.append(rec); print(rec,flush=True)
pd.DataFrame(out).to_csv('zt_policy_results.csv',index=False)
