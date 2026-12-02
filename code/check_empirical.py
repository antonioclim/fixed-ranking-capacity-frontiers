"""Independent check of all empirical interval components and release-source identity.
Re-fits only outer target models; checks direct component-root interpolation rather
than using the slope-jump implementation. LP checks relaxed interval endpoints.
No protected individual rows/scores are written.
"""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
from fractions import Fraction as Q
from zipfile import ZipFile
import numpy as np,pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
from frontier import make_curve,at,inverse
Z=Q(0);O=Q(1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def independent_segments(curve,T,a):
    # Direct evaluation of the absolute deviations at each sign change.
    # Does not use positive-part slopes, event jumps, production clipping or merging.
    if a==1:
        m,_=at(curve,a);z=sum(abs(x-a*t) for x,t in zip(m,T))/2
        return [(a,a,z,z)]
    seg=[]
    for j,(l,r) in enumerate(zip(curve['q'][:-1],curve['q'][1:])):
        if r<=a:continue
        lo=max(a,l);hi=r;left=curve['m'][j];right=curve['m'][j+1]
        dl=[x-l*t for x,t in zip(left,T)];dr=[x-r*t for x,t in zip(right,T)]
        pts={lo,hi}
        for x,y in zip(dl,dr):
            if x*y<0:
                root=l+(r-l)*x/(x-y)
                if lo<root<hi:pts.add(root)
        pts=sorted(pts)
        losses=[sum(abs(x+(p-l)*(y-x)/(r-l)) for x,y in zip(dl,dr))/2 for p in pts]
        seg.extend((p,q,x,y) for p,q,x,y in zip(pts[:-1],pts[1:],losses[:-1],losses[1:]))
    return seg

def intervals_from_segments(seg,d):
    out=[]
    for l,r,x,y in seg:
        x-=d*l;y-=d*r
        if min(x,y)>0:continue
        if x>0:l=(l*(-y)+r*x)/(x-y)
        elif y>0:r=(l*y-r*x)/(y-x)
        if out and l<=out[-1][1]:out[-1]=(out[-1][0],max(r,out[-1][1]))
        else:out.append((l,r))
    return out

def lp_relax(A,W,T,a,d):
    G=len(T); # x, z, v. x - T*v <= z; sum z <= d*v; sum x=v
    M=np.zeros((G+1,2*G+1));M[:G,:G]=np.eye(G);M[:G,G:2*G]=-np.eye(G);M[:G,-1]=-np.asarray(T,float);M[-1,G:2*G]=1;M[-1,-1]=-float(d)
    eq=np.r_[np.ones(G),np.zeros(G),-1.].reshape(1,-1); bounds=[(float(x),float(w)) for x,w in zip(A,W)]+[(0,None)]*G+[(float(a),1.)];obj=np.zeros(2*G+1);obj[-1]=1
    p=linprog(obj,A_ub=M,b_ub=np.zeros(G+1),A_eq=eq,b_eq=[0],bounds=bounds,method='highs')
    if p.status==2:return None
    if not p.success:raise RuntimeError(p.message)
    q=linprog(-obj,A_ub=M,b_ub=np.zeros(G+1),A_eq=eq,b_eq=[0],bounds=bounds,method='highs')
    if not q.success:raise RuntimeError(q.message)
    return (p.x[-1],q.x[-1])

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--software-zip',type=Path,required=True);p.add_argument('--fat',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--historical',type=Path,required=True);a=p.parse_args()
    root=a.repo.resolve()/'acquisition';sys.path.insert(0,str(root/'software'))
    from pilot_data import load_raw,load_frozen,encode_routine
    from run_h4_pilot import prepare_cohorts,membership,array_digest
    from run_h5_followup import fit
    t0=time.time(); assert sha(a.software_zip)=='520f2c001d47df7e028497ae933109786be77e7f62dccb9c434f4497b8179975'
    with ZipFile(a.software_zip) as z:
        members=[n for n in z.namelist() if not n.endswith('/')]
        for n in members:assert (a.repo/n).read_bytes()==z.read(n),n
    rr=json.loads((a.results/'RUN_RECEIPT.json').read_text());d=pd.read_csv(a.results/'source_diagnostics.csv');s=pd.read_csv(a.results/'scenario_results.csv',dtype={'exact_first_rational':str,'vector_L_rational':str,'vector_U_rational':str,'exact_last_rational':str});iv=pd.read_csv(a.results/'exact_intervals.csv',dtype={'start_rational':str,'end_rational':str});old=pd.read_csv(a.historical);old=old[old.policy=='Full']
    agg=d.groupby(['country','family','quota'],as_index=False)[['baseline_yield','rich_yield','inverse_pct','nominal_tv_pp','inverse_tv_pp']].mean();merged=agg.merge(old,on=['country','family','quota'],validate='one_to_one');assert len(merged)==88
    err={k:float(v) for k,v in {'rich_yield':abs(merged.rich_yield-merged.cases_per_100_expected_contacts).max(),'yield_difference':abs(merged.rich_yield-merged.baseline_yield-merged.yield_delta_vs_B).max(),'inverse_pp':abs(merged.inverse_pct-100*merged.B_inverse_at_policy_cases).max(),'nominal_tv_pp':abs(merged.nominal_tv_pp-merged.sector_tv_vs_B_pp).max(),'inverse_tv_pp':abs(merged.inverse_tv_pp-merged.sector_tv_vs_equivalent_B_pp).max()}.items()};assert max(err.values())<1e-8
    for name,h in rr['outputs'].items():assert sha(a.results/name)==h
    h7=json.loads((root/'protocol/H7_PROTOCOL.json').read_text());h4=json.loads((root/'protocol/H4_PROTOCOL.json').read_text());raw=load_raw(a.fat);frozen=load_frozen(root/'inputs/run_e4_frozen_analysis_v1.0.2.py');cohorts,_=prepare_cohorts(raw,frozen,h4);frame=cohorts['planning'];frame['plan_MOST']=frame.MOST;primary=frame[frame.country.isin(h7['primary_sources'])].copy();countries=sorted(primary.reporting_country.unique());exact_n=lp_n=fit_n=0;lp_err=0.;pieces=0
    fmap={(x['held'],x['family'],x['policy']):x for x in rr['fit_records']}
    with threadpool_limits(limits=1):
      for held in [*countries,'SECONDARY']:
        train=primary[primary.reporting_country.ne(held)].copy();test=(frame[frame.country.isin(h7['secondary_sources'])] if held=='SECONDARY' else primary[primary.reporting_country.eq(held)]).copy().sort_values(['country','firmid'],kind='stable').reset_index(drop=True)
        for family in ['logistic','tree']:
          scores={}
          for name,policy in [('B',family+'_B'),('Full',family+'_B_plan_MOST5')]:
            sc,params=fit(train,test,policy);scores[name]=sc;rec=fmap[held,family,name];assert array_digest(sc)==rec['score_sha256'];assert params['train_membership_sha256']==rec['train_membership_sha256'];assert membership(test)==rec['target_membership_sha256'];fit_n+=1
          for source,ix in test.groupby('country',sort=True).groups.items():
            ix=np.asarray(ix,int);part=test.loc[ix];w=part.eval_weight.to_numpy(float);y=part.event.to_numpy(bool);g=encode_routine(part).sector.to_numpy(str);b=make_curve(scores['B'][ix],w,y,g);r=make_curve(scores['Full'][ix],w,y,g,b['levels']);W=b['m'][-1]
            for q in h7['quotas']:
              q0=Q(float(q));mr,k=at(r,q0);T=tuple(x/q0 for x in mr);u=inverse(b,k);a0=max(q0,u);A,_=at(b,a0);seg=independent_segments(b,T,a0);pieces+=len(seg)
              for tol in (0,1,2,5,10):
                delta=Q(tol,100);f=intervals_from_segments(seg,delta);mask=(s.source==source)&(s.family==family)&np.isclose(s.quota_pct,q*100)&(s.tolerance_pp==tol);row=s[mask];assert len(row)==1;row=row.iloc[0];ir=iv[(iv.source==source)&(iv.family==family)&np.isclose(iv.quota_pct,q*100)&(iv.tolerance_pp==tol)].sort_values('component');expected=[(Q(x),Q(y)) for x,y in zip(ir.start_rational,ir.end_rational)];assert f==expected,(source,family,q,tol);assert len(f)==row.exact_components;exact_n+=1
                actual=lp_relax(A,W,T,a0,delta);expected=None if pd.isna(row.vector_L_rational) else (float(Q(row.vector_L_rational)),float(Q(row.vector_U_rational)))
                assert (actual is None)==(expected is None),(source,family,q,tol,actual,expected)
                if actual is not None:
                    e=max(abs(x-y) for x,y in zip(actual,expected));assert e<2e-7;lp_err=max(lp_err,e)
                lp_n+=1
        print(held,'checked',exact_n,'frontiers',flush=True)
    assert exact_n==lp_n==560 and fit_n==48
    out={'status':'PASS','scope':'Independent component-root interval evaluation; floating LP relaxed endpoint oracle; deterministic refit and historical aggregate comparisons; no external validation. Shared curve construction, independently evaluated constraints.','published_software_sha256':sha(a.software_zip),'source_archive_members_byte_identical':len(members),'historical_country_model_quota_comparisons':len(merged),'historical_max_abs_errors':err,'fit_score_hashes_reproduced':fit_n,'independent_exact_frontier_comparisons':exact_n,'relaxed_interval_LP_comparisons':lp_n,'relaxed_LP_max_abs_endpoint_error':lp_err,'independent_linear_pieces':pieces,'elapsed_seconds':time.time()-t0}
    (a.results.parent/'EMPIRICAL_INDEPENDENT_CHECK.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
