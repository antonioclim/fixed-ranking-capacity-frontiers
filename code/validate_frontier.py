"""Independent exact subset/vertex oracles and floating LP comparisons for certificates."""
from fractions import Fraction as Q
from itertools import combinations
import json, random
import numpy as np
from scipy.optimize import linprog
from frontier import make_curve,at,inverse,dist,scalar_start,vector_interval,loss_segments,feasible,min_tv
Z=Q(0); O=Q(1)

def subsets(n):
    return [s for k in range(n+1) for s in combinations(range(n),k)]

def bounds_from_constraints(lo,hi,constraints):
    # independent interval intersection for b + c*v <= 0
    for b,c in constraints:
        if c==0:
            if b>0:return None
        elif c>0:hi=min(hi,-b/c)
        else:lo=max(lo,-b/c)
        if lo>hi:return None
    return lo,hi

def vector_oracle(A,W,T,a,d,b=O):
    ss=subsets(len(T)); cons=[]
    for S in ss:
        t=sum(T[j] for j in S); z=sum(A[j] for j in S);w=sum(W[j] for j in S)
        cons.extend([(z,-t-d),(-w,t-d)])
    return bounds_from_constraints(a,b,cons)

def direct_curve(scores,weights,cases,labels,levels,v):
    # Direct per-row tie allocation, no prefix routine or interpolation from implementation.
    w=[Q(float(x)) for x in weights]; total=sum(w);w=[x/total for x in w]
    remain=v; a=[Z]*len(w)
    for s in sorted(set(scores),reverse=True):
        ids=[i for i,t in enumerate(scores) if t==s]; mass=sum(w[i] for i in ids)
        p=min(O,remain/mass)
        for i in ids:a[i]=w[i]*p
        remain-=mass*p
    assert remain==0
    return tuple(sum(a[i] for i,g in enumerate(labels) if g==k) for k in levels),sum(a[i]*cases[i] for i in range(len(w)))

def exact_oracle(curve,T,a,d,b=O):
    # For each fixed score block, TV <= d iff every subset imbalance <= d*v.
    # No sign breakpoints or slope-jump algorithm is used.
    ss=subsets(len(T)); intervals=[]
    for j,(l,r) in enumerate(zip(curve['q'][:-1],curve['q'][1:])):
        lo=max(a,l);hi=min(b,r)
        if lo>hi:continue
        left=curve['m'][j];right=curve['m'][j+1]
        slope=[(y-x)/(r-l)-t for x,y,t in zip(left,right,T)]
        const=[x-l*(s+t) for x,s,t in zip(left,slope,T)]
        con=[(sum(const[g] for g in S),sum(slope[g] for g in S)-d) for S in ss]
        iv=bounds_from_constraints(lo,hi,con)
        if iv:
            if intervals and intervals[-1][1]>=iv[0]:intervals[-1]=(intervals[-1][0],max(intervals[-1][1],iv[1]))
            else:intervals.append(iv)
    return intervals

def vector_lp(A,W,T,a,d,v):
    # x, z: z>=x-vT, z>=0, sum z is minimal excess.
    G=len(A);c=np.r_[np.zeros(G),np.ones(G)]; mat=np.c_[np.eye(G),-np.eye(G)]
    res=linprog(c,A_ub=mat,b_ub=np.asarray([float(v*t) for t in T]),A_eq=[np.r_[np.ones(G),np.zeros(G)]],b_eq=[float(v)],bounds=[(float(x),float(w)) for x,w in zip(A,W)]+[(0,None)]*G,method='highs')
    if not res.success:raise RuntimeError(res.message)
    exp=max(sum(max(Z,x-v*t) for x,t in zip(A,T)),sum(max(Z,v*t-w) for w,t in zip(W,T)))
    assert abs(res.fun-float(exp))<2e-8
    return abs(res.fun-float(exp))

def main():
    rng=random.Random(63170); exact=vec=points=lp=0; maxerr=0.; disconnected=single=empty=0; strict=0; permutation=0
    # Includes tied scores, zero target sectors, zero case mass, absent sectors, exact equality, singleton intervals.
    for j in range(600):
        n=rng.randint(3,14); G=rng.randint(2,5);w=[rng.randint(1,12) for _ in range(n)];y=[rng.randint(0,1) for _ in range(n)];g=[rng.randrange(G) for _ in range(n)]
        s=[rng.randrange(4) for _ in range(n)]; sr=[rng.randrange(4) for _ in range(n)];levels=tuple(range(G))
        b=make_curve(s,w,y,g,levels);r=make_curve(sr,w,y,g,levels);q0=Q(rng.randint(1,9),10)
        mr,K=direct_curve(sr,w,y,g,levels,q0);assert at(r,q0)==(mr,K)
        T=tuple(x/q0 for x in mr);u=inverse(b,K);a=max(q0,u);A,ca=at(b,a);W=b['m'][-1]
        assert direct_curve(s,w,y,g,levels,a)==(A,ca) and ca>=K and at(b,u)[1]==K
        for v in [Z,q0,a,O,Q(rng.randrange(11),10),*b['q']]:
            assert direct_curve(s,w,y,g,levels,v)==at(b,v);points+=1
        perm=list(range(n));rng.shuffle(perm);bp=make_curve([s[i] for i in perm],[w[i] for i in perm],[y[i] for i in perm],[g[i] for i in perm],levels);assert b==bp;permutation+=1
        for d in [Z,Q(1,100),Q(1,20),Q(1,5),O]:
            v=vector_interval(A,W,T,a,d);vv=vector_oracle(A,W,T,a,d);assert v==vv;vec+=1
            seg=loss_segments(b,T,a);f=feasible(seg,d);ff=exact_oracle(b,T,a,d);assert f==ff;exact+=1
            if len(f)>1:disconnected+=1
            if f and any(l==h for l,h in f):single+=1
            if not f:empty+=1
            m0,_=at(b,q0);mu,_=at(b,u);L=scalar_start(q0,u,m0,mu,T,d)
            if v:assert L is not None and L<=v[0]
            if v is None or (v and L is not None and v[0]>L):strict+=1
            for l,h in f:
                assert v is not None and v[0]<=l<=h<=v[1]
                for x in [l,h,(l+h)/2]:
                    m,c=direct_curve(s,w,y,g,levels,x);assert c>=K and dist(m,x,T)<=d
        if j<300:
            v=a+(1-a)*Q(rng.randrange(11),10); maxerr=max(maxerr,vector_lp(A,W,T,a,Z,v));lp+=1
    # General relaxation tests with arbitrary target (not necessarily originating from same population).
    for j in range(300):
        G=rng.randint(2,6);Wraw=[rng.randint(0,20) for _ in range(G)];Wraw[0]+=1;W=[Q(x,sum(Wraw)) for x in Wraw]
        A=[x*Q(rng.randint(0,10),10) for x in W];a=sum(A)
        if not a:A[0]=W[0]/2;a=sum(A)
        tr=[rng.randint(0,20) for _ in range(G)];tr[0]+=1;T=[Q(x,sum(tr)) for x in tr]
        d=Q(rng.randint(0,10),20);v=vector_interval(A,W,T,a,d);assert v==vector_oracle(A,W,T,a,d);vec+=1
        v=a+(1-a)*Q(rng.randrange(11),10);maxerr=max(maxerr,vector_lp(A,W,T,a,d,v));lp+=1
    # Explicit nonmonotone case, complete impossibility at exact match, point-only feasible, all-tied and plateau cases.
    # Sectors A,B,A,B, equal weights, target 1/2,1/2: equality at capacities 1/2 and 1.
    b=make_curve([4,3,2,1],[1,1,1,1],[1,0,1,0],[0,1,0,1]);T=(Q(1,2),Q(1,2));assert feasible(loss_segments(b,T,Q(1,4)),Z)==[(Q(1,2),Q(1,2)),(O,O)]
    assert inverse(b,Q(1,4))==Q(1,4)
    assert inverse(b,Z)==Z
    t=make_curve([0,0],[1,3],[0,1],[0,1]);assert feasible(loss_segments(t,(Q(1,4),Q(3,4)),Q(1,4)),Z)==[(Q(1,4),O)]
    assert vector_interval([Q(2,5),Z],[Q(4,5),Q(1,5)],[Q(1,2),Q(1,2)],Q(2,5),Z) is None
    assert vector_interval([Q(1,2),Z],[Q(1,2),Q(1,2)],[Z,O],Q(1,2),Z) is None
    assert feasible(loss_segments(t,(Q(1,4),Q(3,4)),O),Z)==[(O,O)]
    result={'status':'PASS','random_seed':63170,'ranking_instances':600,'general_relaxation_instances':300,'exact_frontier_subset_comparisons':exact,'vector_subset_comparisons':vec,'direct_tie_curve_checks':points,'permutation_checks':permutation,'independent_LP_checks':lp,'LP_max_absolute_error':maxerr,'synthetic_disconnected_frontiers':disconnected,'synthetic_frontiers_with_singletons':single,'synthetic_empty_frontiers':empty,'strict_vector_improvement_or_empty':strict,'explicit_edge_case_assertions':7,'scope':'Exact arithmetic and numerical LP tests on synthetic fixtures; not proof of originality or population inference.'}
    open('VALIDATION.json','w').write(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
