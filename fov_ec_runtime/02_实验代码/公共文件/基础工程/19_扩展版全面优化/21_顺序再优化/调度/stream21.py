"""Light adapter to run v20 scoring after a v21 scheduling trial. No global changes outside process."""
from sched21 import bind21,BANK
from live20 import Proposed20
class Candidate21(Proposed20):
    def __init__(self,fold,label):
        if label not in BANK:raise ValueError(label)
        super().__init__(fold)
        self.policy18=self.policy19=label
        self.reset()
    def reset(self):
        with bind21():super().reset()
    def process(self,read):
        with bind21():return super().process(read)
