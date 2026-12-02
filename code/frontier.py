"""Exact rational certificates for nested weighted fixed-ranking screening.
Mass calculations use exactly represented binary64 weights; no I/O or fitting.
"""
from fractions import Fraction as Q
from bisect import bisect_left
import numpy as np
Z=Q(0); O=Q(1)

def rat(x): return x if isinstance(x,Q) else Q(float(x))

def make_curve(scores,weights,cases,labels,levels=None):
    s=np.asarray(scores,float); w=np.asarray(weights,float); y=np.asarray(cases); g=np.asarray(labels)
    if s.ndim!=1 or not len(s) or any(t.shape!=s.shape for t in (w,y,g)): raise ValueError('Nonempty matching vectors required')
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(w)) or np.any(w<=0) or not np.all(np.isin(y,[0,1])): raise ValueError('Finite scores, positive weights and binary outcomes required')
    levels=tuple(sorted(set(g))) if levels is None else tuple(levels)
    if len(set(levels))!=len(levels) or not set(g)<=set(levels): raise ValueError('Invalid sector domain')
    ix={g:i for i,g in enumerate(levels)}; G=len(levels)
    pairs=[float(x).as_integer_ratio() for x in w]; scale=max(d for n,d in pairs)
    ints=[n*(scale//d) for n,d in pairs]; total=sum(ints)
    order=np.argsort(-s,kind='stable'); ordered=s[order]
    starts=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1]; ends=np.r_[starts[1:],len(order)]
    bounds=[Z]; prefix=[(Z,)*G]; case_prefix=[Z]; cum=[0]*G; c=0; n=0
    for start,end in zip(starts,ends):
        for i in order[start:end]:
            v=ints[i]; cum[ix[g[i]]]+=v;c+=v*int(y[i]);n+=v
        bounds.append(Q(n,total));prefix.append(tuple(Q(w,total) for w in cum));case_prefix.append(Q(c,total))
    assert bounds[-1]==1 and sum(prefix[-1])==1
    return {'levels':levels,'q':tuple(bounds),'m':tuple(prefix),'c':tuple(case_prefix)}

def at(curve,v):
    v=rat(v);q=curve['q'];m=curve['m'];c=curve['c']
    if not Z<=v<=O: raise ValueError('Quota outside [0,1]')
    j=bisect_left(q,v)
    if q[j]==v:return m[j],c[j]
    t=(v-q[j-1])/(q[j]-q[j-1])
    return tuple(x+t*(y-x) for x,y in zip(m[j-1],m[j])), c[j-1]+t*(c[j]-c[j-1])

def inverse(curve,k):
    k=rat(k);c=curve['c'];q=curve['q']
    if not Z<=k<=c[-1]:raise ValueError('Infeasible case mass')
    j=bisect_left(c,k)
    if c[j]==k:return q[j]
    return q[j-1]+(k-c[j-1])*(q[j]-q[j-1])/(c[j]-c[j-1])

def dist(m,v,T):
    if not v>0:raise ValueError('Positive quota required')
    return sum(max(Z,x-v*t) for x,t in zip(m,T))/v

def scalar_start(q0,u,m0,mu,T,delta):
    L=max(q0,u)
    for a,M in [(q0,m0),(u,mu)]:
        if a==0:continue
        d=dist(M,a,T);den=1-d+delta
        if den==0:return None
        L=max(L,a/den)
    return L

def vector_interval(A,W,T,a,delta,upper=O):
    """Sharp relaxation interval. All nested extensions of the anchor are allowed."""
    if len(A)!=len(W) or len(T)!=len(A) or sum(A)!=a or sum(W)!=1 or sum(T)!=1 or not Z<a<=upper<=1 or delta<0 or any(not Z<=x<=w or t<0 for x,w,t in zip(A,W,T)): raise ValueError('Invalid masses, target or domain')
    L,U=a,upper
    order=sorted(range(len(T)),key=lambda g:(T[g]==0,A[g]/T[g] if T[g] else Z),reverse=True)
    s=t=Z
    for g in order:
        s+=A[g];t+=T[g];den=t+delta
        if den==0:
            if s>0:return None
        else:L=max(L,s/den)
    order=sorted((g for g in range(len(T)) if T[g]>0),key=lambda g:W[g]/T[g])
    s=t=Z
    for g in order:
        s+=W[g];t+=T[g]
        if t>delta:U=min(U,s/(t-delta))
    return (L,U) if L<=U else None

def clip_linear(l,r,fl,fr):
    if fl<=0 and fr<=0:return (l,r)
    if fl>0 and fr>0:return None
    if l==r:return (l,r) if fl<=0 else None
    root=l+(r-l)*fl/(fl-fr)
    return (l,root) if fl<=0 else (root,r)

def merge(intervals):
    out=[]
    for l,r in sorted(intervals):
        assert l<=r
        if out and l<=out[-1][1]:out[-1]=(out[-1][0],max(r,out[-1][1]))
        else:out.append((l,r))
    return out

def loss_segments(curve,T,a,upper=O):
    """Piecewise-linear unnormalised TV loss on [a,upper]. Split at component roots."""
    if not Z<a<=upper<=1 or len(T)!=len(curve['levels']) or sum(T)!=1 or any(t<0 for t in T):raise ValueError('Invalid target/domain')
    if a==upper:
        m,_=at(curve,a);z=dist(m,a,T)*a;return [(a,upper,z,z)]
    q=curve['q'];m=curve['m'];out=[]; j0=max(0,bisect_left(q,a)-1)
    for j in range(j0,len(q)-1):
        l,r=q[j:j+2]
        if l>=upper:break
        if r<=a:continue
        lo=max(l,a);hi=min(r,upper)
        dl=tuple(x-l*t for x,t in zip(m[j],T));dr=tuple(x-r*t for x,t in zip(m[j+1],T))
        slopes=tuple((y-x)/(r-l) for x,y in zip(dl,dr))
        values=tuple(x+(lo-l)*s for x,s in zip(dl,slopes));loss=sum(max(Z,x) for x in values)
        slope=sum(s for x,s in zip(values,slopes) if x>0 or (x==0 and s>0));jumps={}
        for x,s in zip(values,slopes):
            if s:
                root=lo-x/s
                if lo<root<hi:jumps[root]=jumps.get(root,Z)+abs(s)
        last=lo
        for point in sorted([*jumps,hi]):
            end=loss+(point-last)*slope;assert end>=0
            out.append((last,point,loss,end));last=point;loss=end;slope+=jumps.get(point,Z)
    assert out and out[0][0]==a and out[-1][1]==upper
    return out

def feasible(segments,delta):
    if delta<0:raise ValueError('Negative tolerance')
    return merge([iv for l,r,fl,fr in segments if (iv:=clip_linear(l,r,fl-delta*l,fr-delta*r)) is not None])

def min_tv(segments):
    return min((f/v,v) for l,r,fl,fr in segments for v,f in ((l,fl),(r,fr)))

def intersects(intervals,b):return bool(intervals and intervals[0][0]<=b)
