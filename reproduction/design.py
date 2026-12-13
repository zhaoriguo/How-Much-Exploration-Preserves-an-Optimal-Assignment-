"""Finite menu / prescribed retention solver, no optimisation of a continuous menu.
Units: n=k+2, S=Z/sqrt(n) in contrast coordinates, G=S.T@S.
Default sigma^2/n=target MSE=1. First edge links times 1 and 2.
"""
from itertools import product
from dataclasses import dataclass
import numpy as np
from scipy.linalg import helmert
from scipy.optimize import linear_sum_assignment
from cooperation import save

@dataclass
class Policy:
    a: np.ndarray
    S: np.ndarray
    value: float
    work: float
    loss: float

def pencil(a,p,eta):
    a,p=np.asarray(a),np.asarray(p)
    off=-np.maximum(0.,a*(1-p)-eta*p)
    return np.diag(np.r_[1+a*a,1.])+np.diag(off,1)+np.diag(off,-1)

def modes(K,k,d):
    # Never mix eigenspaces across disconnected time blocks.
    T=len(K)
    cut=np.r_[0,np.where(K.diagonal(1)==0)[0]+1,T]
    ww=[]
    for i,j in zip(cut,cut[1:]):
        ev,U=np.linalg.eigh(K[i:j,i:j])
        for v,u in zip(ev,U.T):
            ww.append((v,np.pad(u,(i,T-j))))
    ww.sort(key=lambda z:z[0])
    S=np.zeros((T,k,d))
    lam=np.zeros(d)
    for j in range(d):
        lam[j],S[:,j%k,j]=ww[j//k]
    return lam,S

class Solver:
    def __init__(self,k,d,p,menu,scale=1.):
        self.p=np.asarray(p,dtype=float)
        self.menu=np.unique(np.atleast_2d(menu).astype(float),axis=0)
        self.scale=scale
        self.T=T=len(p)+1
        self.k,self.d=k,d
        assert self.menu.shape[1]==T-1 and k*T>=d and scale>0
        assert np.all((0<=self.menu)&(self.menu<=1)) and np.all((0<=self.p)&(self.p<=1))
        self.end=np.max(np.divide(self.menu*(1-self.p),self.p,out=np.zeros_like(self.menu),where=self.p>0),initial=0.)
        self.diag=np.column_stack((1+self.menu**2,np.ones(len(self.menu))))
        self.mult=np.bincount(np.arange(d)//k,minlength=T)

    def price(self,eta):
        E,T=len(self.menu),self.T
        mats=np.zeros((E,T,T))
        j=np.arange(T-1)
        mats[:,np.arange(T),np.arange(T)]=self.diag
        off=np.maximum(self.menu*(1-self.p)-eta*self.p,0.)
        # Leave positive links intact, except machine-roundoff at the final breakpoint.
        if eta==self.end:off[:,self.p>0]=0.
        mats[:,j,j+1]=mats[:,j+1,j]=-off
        vals=np.sqrt(np.linalg.eigvalsh(mats))@self.mult
        i=int(vals.argmin())
        a=self.menu[i]
        lam,S=modes(mats[i],self.k,self.d)
        D=np.sum(np.sqrt(lam))
        S*=np.sqrt(self.scale*D/np.sqrt(lam))
        cross=S[:-1]@S[1:].transpose(0,2,1)
        assert np.linalg.eigvalsh(cross).min(initial=0.)>-1.e-6
        h=np.trace(cross,axis1=1,axis2=2)
        loss=max(0.,2*self.p@h)
        work=self.diag[i]@np.sum(S*S,axis=(1,2))-2*(a*(1-self.p))@h
        assert np.isclose(work+eta*loss,self.scale*D**2,rtol=2.e-8)
        return Policy(a,S,self.scale*D**2,work,loss)

    def solve(self,L):
        assert L>=0.
        lo,hi=0.,self.end
        x,y=self.price(lo),self.price(hi)
        if L==0.:
            x=y;prob=0.
        elif x.loss<=L:
            hi=0.; y=x; prob=0.
        else:
            for _ in range(80):
                t=(lo+hi)*.5
                if t==lo or t==hi:break
                z=self.price(t)
                if z.loss>L:x,lo=z,t
                else:y,hi=z,t
                if (hi-lo)*(L-y.loss)<=1.e-10*max(1.,y.value) and (hi-lo)*(x.loss-L)<=1.e-10*max(1.,x.value):break
            prob=(L-y.loss)/(x.loss-y.loss)
        C=prob*x.work+(1-prob)*y.work
        residual=C-(y.value-hi*L)
        assert -1.e-7<=residual<1.e-5 and 0<=prob<=1
        return x,y,dict(L=L,cost=C,eta=hi,prob=prob,loss_hi=x.loss,loss_lo=y.loss,
                          residual=residual,a_hi=x.a,a_lo=y.a)
def rows(S):
    T,k,d=S.shape
    return np.sqrt(k+2)*(np.vstack((helmert(k+1).T,np.zeros((1,k))))@S)
def simulate(design,solver,N,rng,law):
    # Conditional-mean-matched permutations, noise and an intentionally misspecified law.
    x,y,res=design
    k,d,T,p=solver.k,solver.d,solver.T,solver.p
    n=k+2
    Q=np.vstack((helmert(k+1).T,np.zeros((1,k))))
    truth=np.arange(d)/d
    stats=[]
    nx=rng.binomial(N,res['prob'])
    for plan,total in [(x,nx),(y,N-nx)]:
        if not total:continue
        U=rows(plan.S)
        best=sum(m[linear_sum_assignment(-m)].sum() for m in U[:-1]@U[1:].transpose(0,2,1))
        G=np.sum(U.transpose(0,2,1)@U,axis=0)
        idx=np.tile(np.arange(n),(total,1))
        work=np.zeros(total); match=np.zeros(total);rhs=np.zeros((total,d))
        prev=np.zeros((total,n,d))
        for t in range(T):
            if t:
                active=rng.random(total)<p[t-1]
                if law=='uniform':
                    perm=rng.random((active.sum(),n-1)).argsort(1)
                elif law=='cyclic':
                    perm=(np.arange(n-1)+rng.integers(n-1,size=(active.sum(),1)))%(n-1)
                elif law=='swap':
                    perm=np.tile(np.arange(n-1),(active.sum(),1))
                    perm[:,[0,1]]=perm[:,[1,0]]
                else:raise ValueError(law)
                idx[active,:-1]=np.take_along_axis(idx[active,:-1],perm,axis=1)
            V=U[t][idx]
            work+=np.sum((V-(plan.a[t-1] if t else 0)*prev)**2,axis=(1,2))/n
            match+=np.sum(V*prev,axis=(1,2))
            X=Q.T@V
            err=rng.normal(size=(total,k)) if law!='cyclic' else rng.choice([-1.,1.],size=(total,k))
            obs=X@truth+np.sqrt(n)*err
            rhs+=np.einsum('bki,bk->bi',X,obs)
            prev=V
        err=np.linalg.solve(G,rhs.T).T-truth
        stats.append(np.c_[work,2*(best-match)/n,np.sum(err*err,axis=1)])
    raw=np.vstack(stats)
    return dict(mean=raw.mean(0),se=raw.std(0,ddof=1)/np.sqrt(N),N=N)

if __name__=='__main__':
    gen=np.random.default_rng(241201)
    out=[]
    for tag,k,d,p,menu in [
        ('prescribed',3,7,[.2]*4,[[.8]*4]),
        ('varying',3,7,[.25,.1,.42,.17],[[.82,.66,.91,.76]]),
        ('switch',1,2,[1.,.5,1.],[[.25,.5,.5]]),
        ('constant',1,2,[.2]*3,[[a]*3 for a in [0,.25,.50,.75,1]]),
        ('variable',1,2,[.2]*3,list(product([0,.25,.50,.75,1],repeat=3)))]:
        s=Solver(k,d,p,menu)
        free=s.price(0)
        curve=[]
        for j,L in enumerate(np.linspace(0,free.loss,51)):
            sol=s.solve(L)
            row=sol[-1]
            if j in (0,25,50):
                for law in ['uniform','cyclic']+(['swap'] if tag=='prescribed' else []):
                    m=simulate(sol,s,12000,gen,law)
                    row[law]=m
                    if law!='swap':
                        assert np.all(abs(m['mean']-[row['cost'],L,1])<6*m['se']+2.e-7)
            curve.append(row)
        out.append(dict(tag=tag,k=k,d=d,p=p,curve=curve))
        print(tag,'zero/half/free',*[round(z['cost'],6) for z in curve[::25]],'free retention',free.a,flush=True)
    save('design',out)
