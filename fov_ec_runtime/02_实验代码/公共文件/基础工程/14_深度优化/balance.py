"""Pilot online pricing rules when a field has accumulated excess credit."""
from policy14 import Schedule,VARIANTS
import numpy as np
PRICES={
    'cap6':(6.,.5,0.),
    'cap9':(9.,.5,0.),
    'softcap':(8.,.20,0.),
    'utilize':(4.,.09,0.),
    'price':(8.,.0,-.35),
    'price_late':(8.,.0,-.3),
    'longer':(8.,.20,-.25),
    'recycle':(8.,.10,.0),
    'responsive':(8.,.05,.0),
}
class PricePolicy(Schedule):
    def __init__(self,ref,name):
        super().__init__(ref,'soft55_25')
        self.variant=name
    def select(self,w,p):
        cap,rate,cost=PRICES[self.variant]
        # Credit measured exclusively on positions bought before this call and the just-admitted field.
        overdue=max(0.,self.current[0]-cap)
        discount=min(1.8,rate*overdue)
        self.shape=tuple((cost if j>1 or self.variant=='price' else 0.)-discount for j in range(4))
        if self.variant in ('recycle','responsive'):
            paid_surplus=self.current[1]/max(1,self.size)
            self.quiet=25./(1+.20*max(0,paid_surplus-4.))
            if self.variant=='responsive':self.shape=tuple(v+.15*max(0.,2-paid_surplus) for v in self.shape)
        return super().select(w,p)