"""Independent low-dimensional and assignment checks + archived comparison.
Run from any directory. No import of the previous solver.
"""
import json
from pathlib import Path
from itertools import permutations, product
from math import sqrt
import numpy as np
from design import Solver,rows
from cooperation import save,DIR

def two(a,p,L):
    # Optimize the two diagonal entries at a fixed absolute inner product.
    b=1+a*a
    z=a*(1-p)
    u=z/sqrt(b-z*z)
    if p:u=min(u,L/(2*p))
    return 1+b+2*(sqrt(b*(1+u*u))-z*u)

def direct(plan,p):
    # Enumerate the two different permutation sets. No inner-product shortcuts.
    V=rows(plan.S)
    n=V.shape[1]
    active=[list(idx)+[n-1] for idx in permutations(range(n-1))]
    all_idx=list(permutations(range(n)))
    C=float(np.sum(V[0]**2)/n)
    L=0.
    for u,v,a,r in zip(V,V[1:],plan.a,p):
        opt=np.sum((v[all_idx]-u)**2,axis=(1,2)).min()/n
        W=np.array([r/len(active)]*len(active))
        W[0]+=1-r
        C+=W@np.sum((v[active]-a*u)**2,axis=(1,2))/n
        L+=W@np.sum((v[active]-u)**2,axis=(1,2))/n-opt
    risk=np.trace(np.linalg.inv(np.einsum('tki,tkj->ij',V,V)/n))
    return float(max(abs(C-plan.work),abs(L-plan.loss),abs(risk-1)))

def run():
    old=json.loads((DIR.parent.parent/'audit'/'reference_243.json').read_text(encoding='utf-8-sig'))
    errors=[]
    for case in old['cases']:
        s=Solver(case['k'],case['d'],case['p'],[case['a']],case['sigma']**2/(case['n']*case['mse']))
        for cap,work in case['points']:errors.append(abs(s.solve(cap)[2]['cost']-work))
    out=dict(archived_n=len(errors),max_diff=max(errors))
    assert max(errors)<1.e-7
    errors=[]
    for a,p,L in product([0.,.02,.35,.5,.99,1.],[0.,1.e-12,1.e-5,.25,.8,1.],[0.,1.e-14,1.e-6,.1,.55,1.,5.]):
        info=Solver(1,2,[p],[[a]]).solve(L)[2]
        errors.append(abs(two(a,p,L)-info['cost']))
    out.update(two_n=len(errors),two_max=max(errors))
    assert max(errors)<1.e-7
    out['t_one']=Solver(3,2,[],[[]]).solve(0.)[2]['cost']
    assert abs(out['t_one']-4)<1.e-10
    sc=.2**2/(3*.25)
    sol=Solver(1,1,[1.e-12],[[1.]],sc)
    out['edge_case']=dict(archived_free_work=sol.price(0.).work,free_loss=sol.price(0.).loss,cap_zero=sol.solve(0.)[2])
    assert abs(out['edge_case']['cap_zero']['cost']-sc)<1.e-14
    sw=Solver(1,2,[1.,.5,1.],[[.25,.50,.50]])
    ref=(1+sqrt(17/16))**2-.5/8
    q=sw.solve(.5)[2]
    out.update(switch=q,switch_closed=ref)
    assert abs(q['cost']-ref)<1.e-8 and abs(q['prob']-sqrt(17/16)/(1+sqrt(17/16)))<1.e-7
    rng=np.random.default_rng(234046)
    errors=[]
    for k in [1,2,3]:
        for d in range(1,4*k+1):
            p=rng.choice([0.,.05,.5,1.],3)
            menu=rng.choice([.2,.7,1.],(4,3))
            s=Solver(k,d,p,menu)
            for frac in (0.,.38,1.):
                for plan in s.solve(frac*s.price(0.).loss)[:2]:
                    errors.append(direct(plan,p))
    out.update(direct_n=len(errors),direct_max=max(errors))
    assert max(errors)<1.e-8
    # Dense constant-action search with an analytic interpolation bound.
    m=20000
    grid=np.linspace(0.,1.,m+1)
    opt=Solver(1,2,[.2]*3,np.repeat(grid[:,None],3,axis=1)).price(0.)
    ex=Solver(1,2,[.2]*3,[[1.,0.,1.]]).price(0.)
    out['constant']=dict(intervals=m,best=opt.work,a=opt.a,lower=opt.work-8*4*4/(2*m),witness=ex.work)
    assert out['constant']['lower']>ex.work
    theorem_bound=(3+sqrt(21))**2/25
    assert abs(ex.work-2*(15-sqrt(89))/5)<1.e-12 and opt.work>=theorem_bound>ex.work
    out['constant']['analytic_lower']=theorem_bound
    # Old escape statement fails for an isotropic covariance with axial support.
    from math import exp,cos
    out['axial']=dict(d=20,angle=.1,true_prob=1/40,claimed_upper=exp(-10*cos(.1)**2))
    assert out['axial']['true_prob']>out['axial']['claimed_upper']
    z=json.loads((DIR/'design.json').read_text())
    sim=[(r[law],np.array([r['cost'],r['L'],1.])) for v in z for r in v['curve'][::25] for law in ['uniform','cyclic']]
    out['mc']=dict(n=len(sim),max_z=max(np.max(np.abs(s['mean']-t)/np.maximum(1.e-8,s['se'])) for s,t in sim),
                   residual=max(abs(r['residual']) for v in z for r in v['curve']))
    print(out)
    save("audit",out)
if __name__=='__main__':
    run()
