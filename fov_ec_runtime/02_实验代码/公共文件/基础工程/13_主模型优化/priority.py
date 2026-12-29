"""Use forecasts at the current checkpoint to prioritize unresolved fields."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent/'调度研究'))
from adaptive import Adaptive
import numpy as np
VARIANTS=('disagreement','exit','joint','conditional','persistence','near')
class Informed(Adaptive):
    def __init__(self,ref,variant,fold):
        super().__init__(ref,'mass_local',fold)
        self.variant=variant
    def value(self,p,w):
        v=super().value(p,w)
        assert self.current_data.shape==(len(p),4)
        a,b,h,t=self.current_data.T
        prior=self.variant
        if prior=='disagreement':return .8*v+.8*h*(a-p)**2
        if prior=='exit':return (.75+h)*v
        if prior=='joint':return .8*v+.8*(p-b)**2
        if prior=='conditional':return .5*v+.625*super().value(b,w)
        if prior=='persistence':return (.9+.25*t)*v
        if prior=='near':return .75*v+.25*(a-p)**2
        raise ValueError(prior)