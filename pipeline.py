"""EAM pipeline: reliability, hierarchy, XGBoost failure + RUL, anomaly detection, criticality, scheduler, spares, TCO, GenAI."""
import os,json,datetime as dt,warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,joblib,networkx as nx
from scipy.stats import norm
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score,average_precision_score,mean_absolute_error,recall_score
import xgboost as xgb
D,O,M,L='data','output','models','logs'
for p in (O,M,L,'reports',f'{O}/work_orders',f'{O}/root_causes',f'{O}/capital_recommendations'): os.makedirs(p,exist_ok=True)
END=pd.Timestamp('2026-12-15'); SENS=['temperature_c','vibration_mm_s','pressure_bar','current_a','oil_quality_index']
RANGE={'temperature_c':(-20,200),'vibration_mm_s':(0,50),'pressure_bar':(0,30),'current_a':(0,300),'rpm':(0,6000),'oil_quality_index':(0,100)}
LOSS={'Low':200,'Medium':800,'High':2500,'Critical':8000}; CRIT={'Low':20,'Medium':45,'High':70,'Critical':95}
def load(n,dates=()): return pd.read_csv(f'{D}/{n}.csv',parse_dates=list(dates))
def log(f,**k):
    p=f'{L}/{f}'; pd.DataFrame([dict(ts=dt.datetime.now().isoformat(timespec='seconds'),**k)]).to_csv(p,mode='a',header=not os.path.exists(p),index=False)
def audit(action,asset='',detail=''): log('audit_log.csv',action=action,asset_id=asset,detail=detail)
def _env(k,default=''):
    v=os.getenv(k)
    if v: return v.strip()
    try:
        import streamlit as _st
        if k in _st.secrets: return str(_st.secrets[k]).strip()
    except Exception:
        pass
    return default
def _call_gemini(prompt,api_key,model):
    import urllib.request,urllib.error
    model=(model or 'gemini-2.5-flash').strip().removeprefix('models/')
    url=f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    body=json.dumps({'contents':[{'parts':[{'text':prompt}]}],'generationConfig':{'temperature':0.3}}).encode('utf-8')
    req=urllib.request.Request(url,data=body,headers={'Content-Type':'application/json','x-goog-api-key':api_key},method='POST')
    try:
        with urllib.request.urlopen(req,timeout=30) as resp:
            data=json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as he:
        raise RuntimeError(f'HTTP {he.code}') from None
    cands=data.get('candidates') or []
    parts=(cands[0].get('content') or {}).get('parts') or [] if cands else []
    text=''.join(p.get('text','') for p in parts).strip()
    if not text: raise RuntimeError('EmptyResponse')
    return text
def _short_err(e):
    name=type(e).__name__; msg=str(e).lower()
    if any(t in msg for t in ('429','quota','rate limit','ratelimit','insufficient_quota')) or 'ratelimit' in name.lower():
        return f'{name} (quota/rate limit)'
    if 'http ' in msg:
        return f'{name} ({str(e)[:24]})'
    return name
def llm(kind,asset,prompt,fallback):
    out,src,errs=None,'template',[]
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)),'.env'),override=False)
    except Exception:
        pass
    oai_key=_env('OPENAI_API_KEY'); gem_key=_env('GEMINI_API_KEY'); gem_model=_env('GEMINI_MODEL','gemini-2.5-flash')
    oai_err=None
    if oai_key:
        try:
            from langchain_openai import ChatOpenAI
            out=ChatOpenAI(model=_env('OPENAI_MODEL','gpt-4o-mini'),temperature=0.3,timeout=30,max_retries=1).invoke(prompt).content
            if out and str(out).strip():
                out=str(out); src='openai'
            else:
                out=None; oai_err='EmptyResponse'; errs.append(f'OpenAI: {oai_err}')
        except Exception as e:
            out=None; oai_err=_short_err(e); errs.append(f'OpenAI: {oai_err}')
    if out is None and gem_key:
        try:
            out=_call_gemini(prompt,gem_key,gem_model)
            src=f'gemini (OpenAI fallback: {oai_err})' if oai_err else 'gemini'
        except Exception as e:
            out=None; errs.append(f'Gemini: {_short_err(e)}')
    if out is None:
        src=f"template (LLM failed: {'; '.join(errs)})" if errs else 'template'
        out=fallback
    log('genai_log.csv',kind=kind,asset_id=asset,source=src,chars=len(out)); return out
def rubric(t,keys,lo,hi):
    cov=np.mean([k.lower() in t.lower() for k in keys]); n=len(t.split()); return round(5*(.7*cov+.3*(lo*.5<=n<=hi*1.6)),2)
def clean(df):
    df=df.copy()
    for c,(lo,hi) in RANGE.items(): df[c]=pd.to_numeric(df[c],errors='coerce'); df.loc[(df[c]<lo)|(df[c]>hi),c]=np.nan
    df=df.sort_values(['asset_id','timestamp']); cs=list(RANGE); df[cs]=df.groupby('asset_id')[cs].transform(lambda s:s.ffill().bfill()); return df.dropna(subset=cs)
def feats(g):
    o=g[['asset_id','timestamp']].copy()
    for s in SENS:
        r7=g[s].rolling(7,min_periods=3); m30=g[s].rolling(30,min_periods=7).mean()
        o[s+'_m7']=r7.mean(); o[s+'_s7']=r7.std(); o[s+'_tr30']=r7.mean()-m30; o[s+'_d7']=g[s].diff(7)
    o['ambient_c']=22+6*np.sin((g['timestamp'].dt.dayofyear-80)/365*2*np.pi); return o
# ---------- hierarchy ----------
def graph():
    h=load('asset_hierarchy'); G=nx.DiGraph(); G.add_nodes_from(load('assets').asset_id); G.add_edges_from(zip(h.parent_id,h.child_id)); return G
def get_children(G,a): return list(G.successors(a))
def get_ancestors(G,a): return list(nx.ancestors(G,a))
def get_critical_path(G,a,crit):
    path=[a]; cur=a
    while list(G.predecessors(cur)):
        cur=list(G.predecessors(cur))[0]; path.append(cur)
        if crit.get(cur)=='Critical': break
    return path
def hierarchy_metrics(A,fail,G):
    crit=dict(zip(A.asset_id,A.criticality)); val=dict(zip(A.asset_id,A.current_book_value)); dtm=fail.groupby('asset_id').downtime_hours.sum().to_dict(); rk={'Low':0,'Medium':1,'High':2,'Critical':3}; r=[]
    for a in A.asset_id:
        sub=list(nx.descendants(G,a))+[a]
        r.append(dict(asset_id=a,depth=len(get_ancestors(G,a)),fan_out=G.out_degree(a),critical_path=' > '.join(get_critical_path(G,a,crit)),
         subtree_value=sum(val[s] for s in sub),worst_criticality=max((crit[s] for s in sub),key=rk.get),subtree_downtime_h=round(sum(dtm.get(s,0) for s in sub),1)))
    return pd.DataFrame(r)
def reliability(A,mh,fail):
    r=A[['asset_id','type','criticality']].copy(); g=fail.groupby('asset_id')
    r['failures']=r.asset_id.map(g.size()).fillna(0); r['downtime_hours']=r.asset_id.map(g.downtime_hours.sum()).fillna(0)
    mt=fail.merge(A[['asset_id','type']]).groupby('type').downtime_hours.mean()
    r['mttr']=np.where(r.failures>0,r.downtime_hours/r.failures.clip(lower=1),r.type.map(mt).fillna(10)); r['mtbf']=4320/r.failures.clip(lower=1); r['availability']=r.mtbf/(r.mtbf+r.mttr)
    w=mh.groupby('asset_id'); r['total_wo']=r.asset_id.map(w.size()).fillna(0)
    r['preventive_ratio']=r.asset_id.map(mh.assign(p=mh.type=='Preventive').groupby('asset_id').p.mean()).fillna(0)
    r['cost_per_year']=r.asset_id.map(w.cost.sum()).fillna(0)/3
    o=r.sort_values(['failures','downtime_hours'],ascending=False); r['bad_actor']=r.asset_id.isin(o.asset_id.head(int(np.ceil(.1*len(r)))))
    modes=fail.merge(A[['asset_id','type']]).groupby(['type','failure_mode']).size().rename('count').reset_index().sort_values(['type','count'],ascending=[True,False])
    return r,modes
# ---------- ML ----------
def build(A,mh,fail,sp,sens,latest=False):
    ce={'Low':0,'Medium':1,'High':2,'Critical':3}; sav=sp.assign(ok=sp.current_stock>=sp.min_stock).groupby('asset_type').ok.mean()
    fd={a:np.sort(g.failure_date.values) for a,g in fail.groupby('asset_id')}; md={a:np.sort(g.closed_date.dropna().values) for a,g in mh.groupby('asset_id')}
    pc=mh[mh.type!='Emergency'].assign(p=lambda d:d.type=='Preventive').groupby('asset_id').p.mean(); e=np.array([],dtype='datetime64[ns]'); out=[]
    for a,g in sens.groupby('asset_id'):
        if a not in A.index: continue
        f=feats(g.reset_index(drop=True)); f=(f.iloc[-1:] if latest else f.iloc[30::3]).copy()
        if f.empty: continue
        r=A.loc[a]; t=f.timestamp.values; f['age_days']=(f.timestamp-r.install_date).dt.days
        m=md.get(a,e); j=np.searchsorted(m,t)-1; f['days_since_last_maint']=np.where(j>=0,(t-m[np.maximum(j,0)])/np.timedelta64(1,'D') if len(m) else 0,f.age_days.values)
        x=fd.get(a,e); f['preventive_compliance']=pc.get(a,.5); f['hist_failures_365d']=np.searchsorted(x,t)-np.searchsorted(x,t-np.timedelta64(365,'D'))
        f['criticality_encoded']=ce[r.criticality]; f['spare_parts_availability']=sav.get(r.type,1.); f['technician_assigned']=int(r.engineer[1:])
        k=np.searchsorted(x,t); ok=k<len(x); d=np.full(len(t),np.nan); d[ok]=(x[k[ok]]-t[ok])/np.timedelta64(1,'D'); f['rul']=d; f['label']=(d<=30).astype(int); out.append(f)
    return pd.concat(out,ignore_index=True)
def contribs(model,X):
    try:
        import shap; v=shap.TreeExplainer(model).shap_values(X); return np.array(v)
    except Exception: return model.get_booster().predict(xgb.DMatrix(X),pred_contribs=True)[:,:-1]
def train(X):
    X=X.sort_values('timestamp').reset_index(drop=True); q=X.timestamp.quantile([.7,.85]); FE=[c for c in X.columns if c not in('asset_id','timestamp','rul','label')]
    sp=lambda d:(d[d.timestamp<=q.iloc[0]],d[(d.timestamp>q.iloc[0])&(d.timestamp<=q.iloc[1])],d[d.timestamp>q.iloc[1]]); tr,va,te=sp(X)
    spw=(tr.label==0).sum()/max(tr.label.sum(),1); mk=lambda p:xgb.XGBClassifier(**p,scale_pos_weight=spw,eval_metric='aucpr',random_state=0,n_jobs=4)
    best=dict(n_estimators=300,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.8)
    try:
        import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
        def obj(t):
            p=dict(n_estimators=t.suggest_int('n_estimators',100,400),max_depth=t.suggest_int('max_depth',3,7),learning_rate=t.suggest_float('learning_rate',.02,.2,log=True),subsample=.8,colsample_bytree=.8)
            return average_precision_score(va.label,mk(p).fit(tr[FE],tr.label).predict_proba(va[FE])[:,1])
        s=optuna.create_study(direction='maximize'); s.optimize(obj,n_trials=8); best.update(s.best_params)
    except Exception: pass
    clf=mk(best).fit(tr[FE],tr.label); pt=clf.predict_proba(te[FE])[:,1]
    R=X[X.rul.notna()&(X.rul<=45)]; rt,_,re_=sp(R); reg=xgb.XGBRegressor(n_estimators=400,max_depth=4,learning_rate=.03,random_state=0,n_jobs=4).fit(rt[FE],rt.rul); pr=reg.predict(re_[FE]); mae=mean_absolute_error(re_.rul,pr)
    rec=recall_score(te.label,pt>=.5); sh=np.abs(contribs(clf,tr[FE].sample(min(2000,len(tr)),random_state=0))).mean(0)
    m=dict(roc_auc=roc_auc_score(te.label,pt),pr_auc=average_precision_score(te.label,pt),recall_at_0_5=rec,rul_mae_days=mae,rul_mae_pct=100*mae/re_.rul.mean(),
     est_downtime_reduction_pct=100*rec*.75,est_asset_life_extension_pct=100*rec*.3,est_maint_cost_reduction_pct=100*rec*.25,best_params=best,n_train=len(tr),n_test=len(te))
    joblib.dump(dict(model=clf,features=FE),f'{M}/failure_classifier.pkl'); joblib.dump(dict(model=reg,features=FE),f'{M}/rul_predictor.pkl')
    pd.Series(sh,FE).sort_values(ascending=False).rename('mean_abs_shap').to_csv(f'{O}/shap_global.csv'); return clf,reg,FE,m,X
def anomalies(sens,fail):
    rows,par=[],{}; ac=list(RANGE); fd={a:g.failure_date.values for a,g in fail.groupby('asset_id')}
    for a,g in sens.groupby('asset_id'):
        X=g[ac].values; mu,sd=X.mean(0),X.std(0)+1e-9; Z=(X-mu)/sd; iso=IsolationForest(contamination=.03,n_estimators=200,random_state=0).fit(Z)
        s=-iso.score_samples(Z); s=(s-s.min())/(s.max()-s.min()+1e-9); mz=np.clip(np.abs(Z).mean(1)/3,0,1)
        raw=(iso.predict(Z)==-1)|(np.abs(Z).max(1)>=3); r=pd.Series(raw); flag=(r&(r.shift(1,fill_value=False)|r.shift(-1,fill_value=False))).values
        rows.append(pd.DataFrame(dict(asset_id=a,timestamp=g.timestamp.values,anomaly_score=np.maximum(s,mz).round(3),flag=flag))); par[a]=(mu,sd)
    an=pd.concat(rows,ignore_index=True); joblib.dump(par,f'{M}/sensor_anomaly.pkl'); an.to_csv(f'{O}/sensor_anomalies.csv',index=False)
    fl=an[an.flag]; ok=0; lead=0
    for a,t in zip(fl.asset_id,fl.timestamp):
        f=fd.get(a); d=(f-np.datetime64(t))/np.timedelta64(1,'D') if f is not None else np.array([]); ok+=bool(((d>=0)&(d<=45)).any())
    for a,f in fd.items():
        t=an[(an.asset_id==a)&an.flag].timestamp.values
        for x in f: lead+=bool((((x-t)/np.timedelta64(1,'D')>=3)&((x-t)/np.timedelta64(1,'D')<=7)).any())
    return an,dict(anomaly_precision=ok/max(len(fl),1),failures_with_3to7d_anomaly_lead_pct=100*lead/max(sum(len(v) for v in fd.values()),1))
def criticality(A,pred,Hm,rel,mh,w=(.5,.3,.2)):
    c=A[['asset_id','type','criticality','cost']].merge(pred[['asset_id','failure_prob']]).merge(Hm[['asset_id','fan_out']]).merge(rel[['asset_id','downtime_hours']])
    safety=c.criticality.map(CRIT)+c.type.map({'Generator':5,'Compressor':5}).fillna(0); prod=np.clip(c.criticality.map(CRIT)*.6+c.fan_out*8,0,100); ci=c.cost.rank(pct=True)*100
    c['impact_score']=np.clip((w[0]*safety+w[1]*prod+w[2]*ci)/sum(w),0,100).round(1); c['likelihood_score']=(100*(.5*c.failure_prob+.5*np.clip(c.downtime_hours/60,0,1))).round(1); c['risk']=(c.impact_score*c.likelihood_score/100).round(1)
    c['segment']=pd.cut(c.risk,[-1,40,60,80,1e9],labels=['Low','Medium','High','Critical'],right=False); c['downtime_cost']=c.downtime_hours*c.criticality.map(LOSS)
    top=c.sort_values('risk',ascending=False).head(int(.2*len(c))); return c.sort_values('risk',ascending=False),100*top.downtime_cost.sum()/max(c.downtime_cost.sum(),1)
def scheduler(A,pred,crit,N=6):
    P=A.merge(pred[['asset_id','rul_days']]).merge(crit[['asset_id','risk']]); P=P[P.status!='Retired']; ce={'Low':0,'Medium':1,'High':2,'Critical':3}; oem={'Pump':180,'Motor':180,'Compressor':120,'Generator':120,'HVAC':90,'Server':365,'Vehicle':180}; r=[]
    for _,x in P.iterrows():
        c=ce[x.criticality]
        if x.rul_days<30 and c>=2: d,why,pri=7,'RUL<30d & High+ criticality: this week',1
        elif x.rul_days<60 and c>=1: d,why,pri=30,'RUL<60d & Medium+: this month',2
        else: d,why,pri=int(oem[x.type]*(.5+.1*(hash(x.asset_id)%5))),'OEM interval',3
        if d<=90: r.append((pri,-x.risk,x.asset_id,x.engineer,END+pd.Timedelta(days=min(d,6) if pri==1 else d),why,c))
    load,out={},[]
    for pri,_,a,e,s,why,c in sorted(r):
        while True:
            wk=(e,(s-END).days//7)
            if load.get(wk,0)<N: load[wk]=load.get(wk,0)+1; break
            s+=pd.Timedelta(days=7)
        while s.weekday()>=5: s+=pd.Timedelta(days=1)
        out.append(dict(asset_id=a,engineer=e,start=s,end=s+pd.Timedelta(days=1+c//2),priority=pri,reason=why,slot='22:00-06:00 (low-demand)'))
    return pd.DataFrame(out)
def spare_policy(sp,A,z=1.65):
    s=sp.copy(); LT=s.lead_time_days; u=s.avg_daily_use; ce={'Low':1,'Medium':2,'High':3,'Critical':4}
    s['part_criticality']=s.asset_type.map(A.assign(c=A.criticality.map(ce)).groupby('type').c.mean()).round(2)
    s['safety_stock']=(z*np.sqrt(LT*s.sigma_use**2+u**2*s.sigma_lt**2)).round(1); s['reorder_point']=(u*LT+s.safety_stock).round(1)
    eoq=np.sqrt(2*u*365*50/(.2*s.unit_cost)); s['min_level']=s.safety_stock.round(1); s['max_level']=(eoq+s.safety_stock).round(1)
    s['stockout_prob']=(1-norm.cdf((s.current_stock-u*LT)/np.sqrt(LT*s.sigma_use**2+u**2*s.sigma_lt**2+1e-9))).round(3)
    s['stockout_flag']=s.current_stock<s.min_level; s['reorder_flag']=s.current_stock<=s.reorder_point; s['overstock_flag']=s.current_stock>2*s.max_level; s['risk_rank_score']=(s.stockout_prob*s.part_criticality).round(3)
    return s.sort_values('risk_rank_score',ascending=False)
def tco(A,mh,rel,pred):
    t=A[['asset_id','name','type','criticality','cost','install_date','current_book_value']].copy(); g=mh.groupby('asset_id'); age=((END-t.install_date).dt.days/365).clip(lower=.5)
    t['maintenance_cost']=t.asset_id.map(g.cost.sum()).fillna(0); t['downtime_cost']=t.asset_id.map(mh.assign(c=mh.downtime_hours*mh.asset_id.map(A.set_index('asset_id').criticality.map(LOSS))).groupby('asset_id').c.sum()).fillna(0)
    t['energy_cost']=t.type.map({'Pump':3000,'Motor':2500,'Compressor':8000,'Generator':1500,'HVAC':6000,'Server':4000,'Vehicle':2500})*age; t['salvage_value']=t.cost*.1
    t['tco']=(t.cost+t.maintenance_cost+t.downtime_cost+t.energy_cost-t.salvage_value).round(0); t['tco_per_year']=(t.tco/age).round(0)
    t['tco_flag']=t.tco_per_year>2*t.groupby('type').tco_per_year.transform('median')
    rc=mh[(mh.type!='Preventive')&(mh.opened_date>=END-pd.Timedelta(days=1095))].groupby('asset_id').cost.sum(); t['repair_cost_3y']=t.asset_id.map(rc).fillna(0); t['rul_days']=t.asset_id.map(pred.set_index('asset_id').rul_days)
    t['recommendation']=np.where((t.repair_cost_3y>.4*t.cost)&(t.rul_days<365),'Replace',np.where(t.tco_flag,'Review','Repair/Keep')); return t
# ---------- GenAI ----------
def sensor_symptoms(sens,a):
    g=sens[sens.asset_id==a].tail(30)
    if len(g)<8: return 'No sensor history available (new/unsensed asset).'
    d=g.tail(7)[SENS].mean()-g.head(15)[SENS].mean(); return '; '.join(f'{c.replace("_"," ")} {v:+.1f} vs baseline' for c,v in d.items())
def work_order(a,name,typ_,prob,rul,sym,anomaly_z=None,anomaly_alert=None,sim_step=None,simulated=False):
    anom_txt=''
    if anomaly_z is not None:
        alert_lbl='YES' if anomaly_alert else 'NO'
        anom_txt=f"Anomaly reading: max |z| = {float(anomaly_z):.2f} (alert: {alert_lbl})"
    step_txt=f"Latest simulated step: {int(sim_step)}. " if sim_step is not None else ''
    draft_hdr='> **DRAFT — Based on SIMULATED sensor data. Requires human review before scheduling or dispatch.**\n\n' if simulated else '> **DRAFT — Generated recommendation. Requires human review before dispatch.**\n\n'
    data_lbl='SIMULATED ' if simulated else ''
    anom_line=f"{anom_txt}.\n" if anom_txt else ''
    fb=(f"DRAFT WORK ORDER - {name} ({a}, {typ_})\n\n"
        f"Data basis: {data_lbl}readings (no work order ID or calendar date assigned). {step_txt}\n"
        f"Symptoms: {sym}.\n"
        f"{anom_line}"
        f"Model prediction: {prob:.1%} failure probability within 30 days; estimated RUL {rul:.0f} days.\n"
        f"Recommended actions: inspect bearings/seals, check lubrication and alignment, verify cooling, run vibration analysis, replace worn components.\n"
        f"Parts likely needed: bearing set, seal kit, lubricant, filter.\n"
        f"Skill level required: Level 2 maintenance technician{' with electrical certification' if typ_ in('Motor','Generator') else ''}.\n"
        f"Estimated duration: {4 if prob<.7 else 8} hours. Isolate and tag out the asset, notify the operator, and record findings in the maintenance history after human approval.")
    anom_prompt=f" (3) {anom_txt};" if anom_txt else ''
    prompt=(f"Draft a maintenance work order recommendation for {name} ({a}, {typ_}) using ONLY these verified {data_lbl.strip().lower() or 'current'} readings: "
            f"{step_txt}(1) Symptoms: {sym}; (2) Failure prediction: {prob:.1%} probability within 30 days, estimated RUL {rul:.0f} days;{anom_prompt} "
            f"Include: Recommended actions, Parts likely needed, Skill level required, and Estimated duration. "
            f"Strict rules: DO NOT invent or include confidence scores, calendar dates, timestamps, or work order IDs. "
            f"State clearly that this is a DRAFT {'based on simulated data ' if simulated else ''}for human review. Length: 150-200 words.")
    return draft_hdr+llm('work_order',a,prompt,fb)
def root_cause(f):
    fb=json.dumps(dict(whys=[f"Asset {f['asset_id']} stopped ({f['failure_mode']} failure)",f"{f['failure_mode']} wear exceeded tolerance",f"Condition not corrected: {f['root_cause']}",'Preventive task missed or too infrequent','No early-warning alert on sensor drift'],root_cause=f['root_cause'],preventive_action='Tighten PM interval and add inspection checklist',monitoring_action='Alert on temperature+vibration rise (z>=3)',spare_parts_recommendation=f"Stock {f['failure_mode'].lower()} kit"),indent=1)
    return llm('root_cause',f['asset_id'],f"Perform a 5-Why root cause analysis for this failure: {dict(f)}. Return JSON: {{whys: [5], root_cause, preventive_action, monitoring_action, spare_parts_recommendation}}.",fb)
def capital(r):
    roi=r.repair_cost_3y/3*5/max(r.cost,1)
    _inst_raw=r.get('install_date') if hasattr(r,'get') else getattr(r,'install_date',None)
    _inst_dt=pd.to_datetime(_inst_raw,errors='coerce')
    _inst_str=_inst_dt.strftime('%Y-%m-%d') if pd.notna(_inst_dt) else 'Unknown'
    fb=f"CAPITAL REPLACEMENT RECOMMENDATION - {r['name']} ({r.asset_id})\n\n1) Asset summary: {r.type}, criticality {r.criticality}, installed {_inst_str}, lifetime TCO ${r.tco:,.0f} (${r.tco_per_year:,.0f}/yr).\n2) Failure history and impact: recurring failures with ${r.downtime_cost:,.0f} downtime cost to date.\n3) Repair cost trend: ${r.repair_cost_3y:,.0f} spent in last 3 years ({r.repair_cost_3y/r.cost:.0%} of replacement cost).\n4) Replacement cost + ROI: ~${r.cost:,.0f}; projected 5-year ROI {roi:.0%}.\n5) Downtime avoided: a new unit is expected to remove most unplanned stops, cutting production losses and emergency call-outs, and restoring the planned-maintenance regime for this line.\n6) Recommendation: replace within the next capital cycle (target 6-9 months) given RUL of {r.rul_days:.0f} days. Before approval, validate the budget with finance, confirm vendor lead times, plan a phased cut-over during a low-demand window, and keep the old unit as a spare until the new asset passes commissioning tests and stabilises."
    return llm('capital',r.asset_id,f"Write a capital replacement recommendation for {r['name']}. Include: (1) Asset summary + age + TCO; (2) Failure history + impact; (3) Repair cost trend; (4) Replacement cost + ROI; (5) Downtime avoided; (6) Recommendation + timeline. Length: 200-250 words. Data: {dict(r)}",fb)
# ---------- orchestrator ----------
def run(log_fn=print):
    A0,mh,fail,sp,sens=load('assets',['install_date']),load('maintenance_history',['opened_date','closed_date']),load('failure_events',['failure_date']),load('spare_parts'),clean(load('sensor_data',['timestamp']))
    A=A0.set_index('asset_id',drop=False); G=graph(); Hm=hierarchy_metrics(A0,fail,G); Hm.to_csv(f'{O}/hierarchy_metrics.csv',index=False)
    rel,modes=reliability(A0,mh,fail); rel.to_csv(f'{O}/reliability_metrics.csv',index=False); modes.to_csv(f'{O}/failure_modes.csv',index=False); log_fn('reliability done')
    X=build(A,mh,fail,sp,sens); clf,reg,FE,m,X=train(X); log_fn('models trained',round(m['roc_auc'],3),round(m['pr_auc'],3),round(m['rul_mae_pct'],1))
    X['failure_prob']=clf.predict_proba(X[FE])[:,1]; X['rul_pred']=np.clip(reg.predict(X[FE]),0,365); X['health_index']=(100*(1-X.failure_prob)).round(1)
    X[['asset_id','timestamp','failure_prob','rul_pred','health_index']].to_csv(f'{O}/rul_predictions.csv',index=False)
    Lt=build(A,mh,fail,sp,sens,latest=True); Lt['failure_prob']=clf.predict_proba(Lt[FE])[:,1]; Lt['rul_raw']=np.clip(reg.predict(Lt[FE]),0,365); Lt.to_csv(f'{O}/latest_features.csv',index=False)
    rl=rel.set_index('asset_id'); rem=A0.assign(r=lambda d:np.clip((d.expected_life_years*365-(END-d.install_date).dt.days),90,1095)).set_index('asset_id').r; Lt['rul_days']=np.where(Lt.failure_prob>=.2,Lt.rul_raw,np.maximum(Lt.rul_raw,Lt.asset_id.map(rem))).round(0); Lt['source']='model'
    sv=contribs(clf,Lt[FE]); top=[[f'{FE[j]} ({row[j]:+.2f})' for j in np.argsort(-np.abs(row))[:5]] for row in sv]
    pd.concat([Lt[['asset_id']],pd.DataFrame(top,columns=[f'driver{i}' for i in range(1,6)])],axis=1).to_csv(f'{O}/shap_latest.csv',index=False)
    ns=A0[~A0.asset_id.isin(Lt.asset_id)]; hf=fail.groupby('asset_id').size()
    nsd=pd.DataFrame(dict(asset_id=ns.asset_id,failure_prob=np.clip(.03+.04*ns.asset_id.map(hf).fillna(0)+.1*(((END-ns.install_date).dt.days/365)/ns.expected_life_years),0,.9),rul_days=ns.asset_id.map(rem),source='heuristic (no sensor data)'))
    pred=pd.concat([Lt[['asset_id','failure_prob','rul_days','source']],nsd],ignore_index=True); pred.to_csv(f'{O}/predictions_latest.csv',index=False)
    pd.DataFrame(dict(ts=dt.datetime.now().isoformat(timespec='seconds'),action='prediction',asset_id=pred.asset_id,detail=pred.failure_prob.round(3).astype(str)+' | RUL '+pred.rul_days.round(0).astype(str))).to_csv(f'{L}/audit_log.csv',mode='a',header=not os.path.exists(f'{L}/audit_log.csv'),index=False)
    an,am=anomalies(sens,fail); m.update(am); log_fn('anomalies done')
    crit,share=criticality(A0,pred,Hm,rel,mh); crit.to_csv(f'{O}/criticality.csv',index=False); m['top20pct_criticality_downtime_share']=share
    sch=scheduler(A0,pred,crit); sch.to_csv(f'{O}/pm_schedule.csv',index=False)
    spp=spare_policy(sp,A0); spp.to_csv(f'{O}/spare_parts_policy.csv',index=False); T=tco(A0,mh,rel,pred); T.to_csv(f'{O}/tco_analysis.csv',index=False)
    sc={'wo':[],'rc':[],'cap':[]}; d=f'{END:%Y%m%d}'
    for _,r in pred.sort_values('failure_prob',ascending=False).head(10).iterrows():
        a=A.loc[r.asset_id]; t=work_order(a.asset_id,a['name'],a.type,r.failure_prob,r.rul_days,sensor_symptoms(sens,a.asset_id)); open(f'{O}/work_orders/{a.asset_id}_{d}.md','w').write(t)
        sc['wo'].append(rubric(t,['Symptoms','prediction','action','Parts','Skill','duration'],150,200))
    for _,f in fail.sample(10,random_state=0).iterrows():
        t=root_cause(f); open(f'{O}/root_causes/{f.failure_id}.md','w').write(t); sc['rc'].append(rubric(t,['whys','root_cause','preventive_action','monitoring_action','spare_parts'],60,200))
    for _,r in T[T.recommendation=='Replace'].sort_values('tco_per_year',ascending=False).head(8).iterrows():
        t=capital(r); open(f'{O}/capital_recommendations/{r.asset_id}.md','w').write(t); sc['cap'].append(rubric(t,['summary','history','Repair cost','ROI','Downtime','Recommendation'],200,250))
    m.update(work_order_rubric=np.mean(sc['wo']),root_cause_rubric=np.mean(sc['rc']),capital_rubric=np.mean(sc['cap']) if sc['cap'] else None,replace_candidates=int((T.recommendation=='Replace').sum()))
    json.dump(m,open(f'{O}/metrics.json','w'),indent=1,default=float); json.dump(FE,open(f'{M}/features.json','w')); log_fn(json.dumps(m,indent=1,default=float)); return m
if __name__=='__main__': run()
