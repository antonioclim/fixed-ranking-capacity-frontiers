"""Targeted retrospective outer H7 replay. Aggregate results only; no individual predictions saved."""
import argparse,csv,hashlib,json,sys,time,platform
from pathlib import Path
from fractions import Fraction as Q
import numpy as np,pandas as pd,scipy,sklearn
from threadpoolctl import threadpool_limits
from frontier import *
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savecsv(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def serialize(x):return None if x is None else str(x)
def pct(x):return None if x is None else float(x*100)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--fat',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    repo=a.repo.resolve();out=a.out.resolve();root=repo/'acquisition';sys.path.insert(0,str(root/'software'))
    import run_h7 as h7
    from pilot_data import load_raw,load_frozen,encode_routine
    from run_h4_pilot import prepare_cohorts,membership,country,array_digest
    from run_h5_followup import fit
    from acquisition_primitives import allocate
    assert sha(a.fat)=='6d77d3ffb9dcef2ca4534e1c438ddd2e0b357eb852e6c5b48aa5fa6c3cbe2f0e'
    for name,pin in [('H7_PROTOCOL.json',h7.P_SHA),('H7_ADDENDUM_A01.json',h7.A_SHA),('H7_ADDENDUM_A02.json',h7.A02_SHA),('H4_PROTOCOL.json','3a9eef6c9bdf42872422f54a20f216b266d28b47811d47a80ca672043db9ca99')]:assert sha(root/'protocol'/name)==pin
    p=json.loads((root/'protocol/H7_PROTOCOL.json').read_text());h4=json.loads((root/'protocol/H4_PROTOCOL.json').read_text())
    before={str(f.relative_to(repo)):sha(f) for f in repo.rglob('*.py')}
    raw=load_raw(a.fat);frozen=load_frozen(root/'inputs/run_e4_frozen_analysis_v1.0.2.py');cohorts,qa=prepare_cohorts(raw,frozen,h4)
    frame=cohorts['planning'];frame['plan_MOST']=frame.MOST
    primary=frame[frame.country.isin(p['primary_sources'])].copy();countries=sorted(primary.reporting_country.unique())
    assert len(primary)==13996 and len(frame)==14363 and len(countries)==11
    out.mkdir(parents=True,exist_ok=False)
    scenarios=[];intervals=[];diagnostics=[];fits=[];t0=time.time();tol=[Q(0),Q(1,100),Q(2,100),Q(5,100),Q(10,100)]
    with threadpool_limits(limits=1):
      for held in [*countries,'SECONDARY']:
        train=primary[primary.reporting_country.ne(held)].copy()
        test=(frame[frame.country.isin(p['secondary_sources'])] if held=='SECONDARY' else primary[primary.reporting_country.eq(held)]).copy().sort_values(['country','firmid'],kind='stable').reset_index(drop=True)
        assert not set(train.reporting_country)&set(test.reporting_country)
        for family in ['logistic','tree']:
          scores={}
          for name,policy in [('B',family+'_B'),('Full',family+'_B_plan_MOST5')]:
            val,params=fit(train,test,policy);scores[name]=val
            fits.append({'held':held,'family':family,'policy':name,'ntrain':len(train),'ntest':len(test),'train_membership_sha256':params['train_membership_sha256'],'target_membership_sha256':membership(test),'score_sha256':array_digest(val)})
          for source,ix in test.groupby('country',sort=True).groups.items():
            ix=np.asarray(ix,int);part=test.loc[ix];w=part.eval_weight.to_numpy(float);y=part.event.to_numpy(bool);g=encode_routine(part).sector.to_numpy(str)
            b=make_curve(scores['B'][ix],w,y,g);r=make_curve(scores['Full'][ix],w,y,g,b['levels']);W=b['m'][-1]
            for q in p['quotas']:
              q0=Q(float(q)); mr,k=at(r,q0);T=tuple(x/q0 for x in mr);u=inverse(b,k);a0=max(q0,u);A,ka=at(b,a0);m0,k0=at(b,q0);mu,_=at(b,u)
              assert ka>=k
              pB=allocate(scores['B'][ix],w,q);pR=allocate(scores['Full'][ix],w,q);Wfloat=float(np.sum(w))
              legacyB=float(np.dot(w*pB,y)/Wfloat/q*100);legacyR=float(np.dot(w*pR,y)/Wfloat/q*100)
              assert abs(legacyB-pct(k0/q0))<1e-10 and abs(legacyR-pct(k/q0))<1e-10
              seg=loss_segments(b,T,a0);mind,minq=min_tv(seg);budget=min(Q(1),Q(str(q))+Q(1,10));seg_budget=loss_segments(b,T,a0,budget) if a0<=budget else None
              min_budget=min_tv(seg_budget)[0] if seg_budget is not None else None
              dtv=dist(A,a0,T);di=dist(mu,u,T) if u else None;d0=dist(m0,q0,T)
              diagnostics.append({'source':source,'country':country(source),'family':family,'quota':q,'n':len(part),'baseline_blocks':len(b['q'])-1,'rich_blocks':len(r['q'])-1,'sectors':len(T),'baseline_yield':pct(k0/q0),'rich_yield':pct(k/q0),'inverse_pct':pct(u),'nominal_tv_pp':pct(d0),'inverse_tv_pp':pct(di),'anchor_pct':pct(a0),'anchor_tv_pp':pct(dtv),'min_tv_pp':pct(mind),'min_tv_at_pct':pct(minq),'budget_pct':pct(budget),'min_tv_in_budget_pp':pct(min_budget),'linear_pieces':len(seg)})
              for d in tol:
                L=scalar_start(q0,u,m0,mu,T,d);V=vector_interval(A,W,T,a0,d);F=feasible(seg,d)
                for l,h in F:
                  assert V is not None and V[0]<=l<=h<=V[1] and L is not None and L<=l
                  for v in (l,h,(l+h)/2):
                    m,c=at(b,v);assert c>=k and dist(m,v,T)<=d
                if V:assert L is not None and L<=V[0]
                for z in range(len(F)-1):
                    v=(F[z][1]+F[z+1][0])/2;m,c=at(b,v);assert dist(m,v,T)>d
                sc='case_mass_excluded' if a0>budget else 'composition_excluded' if L is None or L>budget else 'anchor_feasible' if dtv<=d else 'unresolved'
                vc='case_mass_excluded' if a0>budget else 'composition_excluded' if V is None or V[0]>budget else 'anchor_feasible' if dtv<=d else 'unresolved'
                ec='case_mass_excluded' if a0>budget else 'composition_excluded' if not intersects(F,budget) else 'feasible'
                row={'source':source,'country':country(source),'family':family,'quota_pct':pct(q0),'tolerance_pp':pct(d),'budget_pct':pct(budget),'case_start_pct':pct(a0),'scalar_L_pct':pct(L),'vector_L_pct':pct(V[0]) if V else None,'vector_U_pct':pct(V[1]) if V else None,'exact_first_pct':pct(F[0][0]) if F else None,'exact_last_pct':pct(F[-1][1]) if F else None,'exact_components':len(F),'scalar_budget_status':sc,'vector_budget_status':vc,'exact_budget_status':ec,'scalar_L_rational':serialize(L),'vector_L_rational':serialize(V[0]) if V else None,'vector_U_rational':serialize(V[1]) if V else None,'exact_first_rational':serialize(F[0][0]) if F else None,'exact_last_rational':serialize(F[-1][1]) if F else None}
                scenarios.append(row)
                for j,(l,h) in enumerate(F):intervals.append({'source':source,'country':country(source),'family':family,'quota_pct':pct(q0),'tolerance_pp':pct(d),'component':j+1,'start_pct':pct(l),'end_pct':pct(h),'start_rational':str(l),'end_rational':str(h)})
        print(held,'complete',len(fits),'fits',len(scenarios),'scenarios',flush=True)
    assert before=={str(f.relative_to(repo)):sha(f) for f in repo.rglob('*.py')}
    assert len(fits)==48 and len(diagnostics)==112 and len(scenarios)==560
    savecsv(out/'source_diagnostics.csv',diagnostics);savecsv(out/'scenario_results.csv',scenarios);savecsv(out/'exact_intervals.csv',intervals)
    receipt={'status':'PASS','scope':'Targeted outer H7 replay, not full nested selector/random comparator replay; retrospective','fit_count':len(fits),'source_count':14,'primary_n':len(primary),'all_n':len(frame),'primary_sources':p['primary_sources'],'secondary_sources':p['secondary_sources'],'families':['logistic','tree'],'quota_count':4,'tolerances_pp':[0,1,2,5,10],'scenario_count':len(scenarios),'data_sha256':sha(a.fat),'elapsed_seconds':time.time()-t0,'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'fit_records':fits,'source_files_unchanged':True,'no_individual_scores_or_identifiers_written':True,'outputs':{f.name:sha(f) for f in out.glob('*.csv')}}
    (out/'RUN_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n');print('PASS',len(scenarios),len(intervals),'intervals',receipt['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
