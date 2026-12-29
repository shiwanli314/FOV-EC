"""Frozen after development, before the 192 paired order checks."""
from integrate14 import *
MAIN='soft55_25'
SELECTED='light_exit'
def changes(p,obs,aux,raw,groups,peer=True,hazard=True):
    lag=(119.-obs['st'])/88.
    a,b,h,t=aux.T
    delta=np.zeros(len(p))
    if peer:
        prior=context(groups,raw,np.ones(len(p)))
        delta+=.06*lag*(odds(prior)-odds(.15))
    if hazard:delta+=h*(a-obs['p'])
    return np.where(obs['lost'],p,expit(odds(p)+delta))
def recheck():
    for idx,order in enumerate([FRESH[:48],FRESH[48:96],FRESH[96:144],FRESH[144:],STRESS]):
        replay14(['Delayed',POLICY,MAIN],order,f'test{idx}')
if __name__=='__main__':recheck()