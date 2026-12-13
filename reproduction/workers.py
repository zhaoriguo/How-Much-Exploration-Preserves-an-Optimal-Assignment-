"""Closed-loop multiclass SGD. Six independent Python worker processes.
Actual bytes crossing local multiprocessing connections, excluding pipe framing.
All roles' batches are pre-positioned. No network connection or machine timing.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import multiprocessing as mp
import struct,zlib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.datasets import load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split
from cooperation import save

E,T,DRAWS,STEPS,BATCH,SCALE=6,16,24,3,32,16384
# Control byte stores mode, second byte stores next role.
def warm_start(cache,center,a):
    if a==1:return cache.copy()
    return np.rint(a*cache+(1-a)*center).astype(np.int32)

def packet(role,a,center,delta,budget):
    # 0=full delta, 1=top-k. Quantised targets are reconstructed exactly in full mode.
    mode=int(budget>0)
    payload=struct.pack('<BB',mode,role)
    if a!=1:payload+=center.astype('<i4').tobytes()
    if not mode:return payload+zlib.compress(delta.astype('<i4').tobytes(),6)
    ix=np.argsort(-np.abs(delta),kind='stable')[:budget]
    return payload+ix.astype('<u2').tobytes()+delta[ix].astype('<i4').tobytes()

def unpack(payload,cache,a,budget):
    mode,role=struct.unpack('<BB',payload[:2])
    off=2
    if a!=1:
        ctr=np.frombuffer(payload,offset=off,count=cache.size,dtype='<i4')
        cache=warm_start(cache,ctr,a)
        off+=cache.size*4
    else:cache=cache.copy()
    if not mode:
        cache+=np.frombuffer(zlib.decompress(payload[off:]),dtype='<i4')
    else:
        ix=np.frombuffer(payload,offset=off,count=budget,dtype='<u2')
        cache[ix]+=np.frombuffer(payload,offset=off+2*budget,dtype='<i4')
    return role,cache

def worker(pipe,worker_id):
    while True:
        task=pipe.recv()
        if task is None:break
        if task[0]=='data':
            _,x,labels,ids,lr=task
            shape=(x.shape[1],labels.shape[1])
            continue
        _,a,budget=task
        role=worker_id
        cache=np.zeros(np.prod(shape),dtype=np.int32)
        for t in range(T):
            w=cache.reshape(shape)/SCALE
            for ix in ids[t,role]:
                xb=x[ix]
                g=xb.T@(softmax(xb@w,axis=1)-labels[ix])/len(ix)
                w-=lr*(g+.002*w)
            proposed=np.rint(w*SCALE).astype('<i4').ravel()
            pipe.send_bytes(proposed.tobytes())
            msg=pipe.recv_bytes()
            role,cache=unpack(msg,cache,a,budget)
            pipe.send_bytes(struct.pack('<II',len(msg),zlib.crc32(cache.tobytes())))
    pipe.close()

def initialise(loader,seed):
    x,y=loader(return_X_y=True)
    ix,te=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed)
    x=np.clip((x-x[ix].mean(0))/np.maximum(x[ix].std(0),1e-6),-5,5)
    x=np.column_stack((x,np.ones(len(x))))
    c=y.max()+1
    labels=np.eye(c)[y[ix]]
    rng=np.random.default_rng(seed)
    # Persistent job specialisation. The exact sampling law is used in the test score.
    mix=.25/c+.75*rng.dirichlet(np.full(c,.3),size=E)
    ids=np.empty((T,E,STEPS,BATCH),dtype=np.int32)
    for j in range(E):
        pr=mix[j,y[ix]]/np.bincount(y[ix])[y[ix]]
        ids[:,j]=rng.choice(len(ix),size=(T,STEPS,BATCH),p=pr)
    weights=mix[:,y[te]]/np.bincount(y[te])[y[te]]
    assignments=np.array([rng.permutation(E) for _ in range(T)])
    coins=rng.uniform(size=T)
    return x[ix],labels,ids,x[te],y[te],weights,assignments,coins

def simulate(pipes,name,seed,test,y,weights,assignments,coins,a,policy,budget):
    c=int(y.max()+1)
    f=test.shape[1]*c
    for pipe in pipes:pipe.send(('start',a,budget))
    cache=np.zeros((E,f),dtype=np.int32)
    jobs=np.arange(E)
    traces=[]
    for t in range(T):
        target=np.empty_like(cache)
        for j,pipe in enumerate(pipes):
            target[jobs[j]]=np.frombuffer(pipe.recv_bytes(),dtype='<i4')
        center=np.rint(cache.mean(0)).astype(np.int32)
        warm=warm_start(cache,center,a)
        dif=target[None,:,:]-warm[:,None,:]
        sq=dif.astype(float)**2
        costs=sq.sum(2)
        if policy=='work':
            jobs=linear_sum_assignment(costs)[1]
        elif policy=='coded':
            if budget:
                # Top-k truncation leaves this squared distortion.
                objective=np.partition(sq,f-budget,axis=2)[:,:,:f-budget].sum(2)
            else:
                objective=np.array([[len(zlib.compress(d.astype('<i4').tobytes(),6))
                                    for d in row] for row in dif])
            jobs=linear_sum_assignment(objective)[1]
        elif policy in ('p50','p100'):
            if coins[t]<(0.5 if policy=='p50' else 1.):jobs=jobs[assignments[t]]
        elif policy!='carry':raise ValueError(policy)
        residual=dif[np.arange(E),jobs]
        sent=0
        for j,pipe in enumerate(pipes):
            msg=packet(jobs[j],a,center,residual[j],budget)
            sent+=len(msg)
            pipe.send_bytes(msg)
            _,cache[j]=unpack(msg,cache[j],a,budget)
        recv=0
        for j,pipe in enumerate(pipes):
            count,checksum=struct.unpack('<II',pipe.recv_bytes())
            assert checksum==zlib.crc32(cache[j].tobytes())
            recv+=count
        assert recv==sent
        actual=cache[np.argsort(jobs)]
        if budget==0:assert np.array_equal(actual,target)
        W=actual.reshape(E,-1,c)/SCALE
        probs=softmax(test@W,axis=2)
        true=probs[:,np.arange(len(y)),y]
        nll=np.mean(np.sum(-weights*np.log(np.maximum(true,1.e-300)),axis=1))
        acc=np.mean(np.sum(weights*(probs.argmax(2)==y),axis=1))
        ens=np.mean(probs.mean(0).argmax(1)==y)
        work=float(costs[np.arange(E),jobs].sum())/(SCALE**2*E)
        best=costs[linear_sum_assignment(costs)].sum()/(SCALE**2*E)
        distortion=np.sum((actual.astype(float)-target)**2)/(SCALE**2*E)
        traces.append([sent,work,best,distortion,nll,acc,ens])
    v=np.array(traces)
    return dict(name=name,seed=seed,a=a,policy=policy,k=budget,
           mode='sparse' if budget else 'full',bytes=int(v[:,0].sum()),
           center_bytes=(0 if a==1 else T*E*f*4),up_bytes=T*E*(4*f+8),
           work=v[:,1].sum(),gap=(v[:,1]-v[:,2]).sum(),dist=v[:,3].sum(),
           nll=v[-1,4],acc=v[-1,5],ensemble=v[-1,6],steps=traces)

def summarize(rows):
    out=[]
    metrics=['bytes','work','gap','dist','nll','acc','ensemble','up_bytes','center_bytes']
    for key in sorted(set((r['name'],r['mode'],r['a'],r['policy']) for r in rows)):
        name,mode,a,policy=key
        samples=[r for r in rows if (r['name'],r['mode'],r['a'],r['policy'])==key]
        ref=[r for r in rows if (r['name'],r['mode'],r['a'],r['policy'])==(name,mode,a,'carry')]
        assert len(samples)==len(ref)==DRAWS
        stat=dict(name=name,mode=mode,a=a,policy=policy,k=samples[0]['k'])
        for m in metrics:
            v=np.array([r[m] for r in samples])
            diff=v-np.array([r[m] for r in ref])
            stat[m]=v.mean();stat[m+'_se']=v.std(ddof=1)/np.sqrt(len(v))
            stat[m+'_diff']=diff.mean();stat[m+'_diff_se']=diff.std(ddof=1)/np.sqrt(len(v))
        if mode=='full':
            for s,r in zip(samples,ref):
                assert np.array_equal(np.array(s['steps'])[:,4:],np.array(r['steps'])[:,4:])
                if policy=='coded':assert s['bytes']<=r['bytes']
                if policy=='work':assert s['work']<=r['work']+1.e-9
        elif mode=='sparse':assert stat['bytes_diff']==0.
        out.append(stat)
    return out

if __name__=='__main__':
    ctx=mp.get_context('spawn')
    pipes=[];processes=[]
    try:
        for j in range(E):
            p,q=ctx.Pipe()
            proc=ctx.Process(target=worker,args=(q,j))
            proc.start(); q.close()
            pipes.append(p);processes.append(proc)
        rows=[]
        for name,loader,base,lr in [('Digits',load_digits,21000,.12),('WDBC',load_breast_cancer,22000,.04)]:
            for seed in range(base,base+DRAWS):
                train,labels,ids,*settings=initialise(loader,seed)
                f=train.shape[1]*labels.shape[1]
                for pipe in pipes:pipe.send(('data',train,labels,ids,lr))
                for a in [1.,.5,0.]:
                    for k in [0,max(1,f//8)]:
                        for policy in ['carry','p50','p100','work','coded']:
                            rows.append(simulate(pipes,name,seed,*settings,a,policy,k))
                if (seed-base+1)%6==0: print(name,seed-base+1,'splits',flush=True)
        summary=summarize(rows)
        save('worker_runs',rows)
        save('workers',dict(E=E,T=T,scale=SCALE,batch=BATCH,steps=STEPS,
                         splits=DRAWS,summary=summary,
                         fields=['bytes','work','optimal_work','distortion','nll','accuracy','ensemble']))
        print('all local worker packet checks passed',len(rows)*T*E,flush=True)
    finally:
        for conn in pipes:
            try:conn.send(None)
            except (BrokenPipeError,EOFError):pass
            conn.close()
        for proc in processes:
            proc.join(8)
            if proc.is_alive():proc.terminate()

