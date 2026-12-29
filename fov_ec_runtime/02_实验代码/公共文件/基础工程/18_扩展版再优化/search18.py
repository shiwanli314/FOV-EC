"""Development-only comparison of credit floors, expected value and continuation coverage."""
from sim18 import *
configs={'spare0':OPTIONS['spare0'],'spare1':OPTIONS['spare1'],'spare4':OPTIONS['spare4'],
         'mass2':OPTIONS['mass2'],'mass4':OPTIONS['mass4']}
for minval in [1,2,3,4]:
    for reserve in [1,2,3]:
        configs[f'm{minval}r{reserve}']=dict(credit=reserve,minval=minval)
for bound in [.0,.05,.15,.30]:
    for reserve in [0,2]:
        configs[f'c{reserve}b{bound}']=dict(credit=reserve,limit=bound,minval=2.)
for name,c in [('several',dict(credit=1,minval=1.5)),('guard',dict(credit=2,minval=2.5)),('allpaid',dict(credit=0,limit=0.))]:
    configs[name]=c
OPTIONS.update(configs)
def screen():
    b=Bench();reps=(-1,-2,0,1,2,3)
    log=[]
    names=list(configs)
    for q in range(0,len(names),4):
        test=simulate18(b.pack,names[q:q+4],reps,'early',store=False)
        for label,d in test.items():
            for j,rep in enumerate(reps):
                o=b.observe(d,j);e=o['extend']
                for method in ['weighted','shrink','mean','flast']:
                    v=combine_post(o,b.later,method)
                    log.append(dict(policy=label,rep=rep,method=method,field=d['field'][j].sum()/275,track=d['reserved'][j].sum()/len(b.r),
                           paid=e.sum(),active=(e&~o['lost']).sum(),**metrics(b.ev,v,o)))
        del test
    write18(pd.DataFrame(log),'延长门槛比较.csv')
if __name__=='__main__':screen()
