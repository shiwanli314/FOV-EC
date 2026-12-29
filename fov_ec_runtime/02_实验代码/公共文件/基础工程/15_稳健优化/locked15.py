"""Primary and secondary systems frozen before new video order trials."""
from fuse15 import *
OPT=library()['half_rel']
RANDOM15=tuple(range(25000,25192))
BLOCKS=tuple(range(26000,26064))
BATCHES=[(f'rnd{k}',RANDOM15[k*48:k*48+48]) for k in range(4)]+[('blocks',BLOCKS)]
def order_group(rep):
    if rep in RANDOM15:return 'random192'
    if rep in BLOCKS:return ['blocks_small','blocks_large','blocks_low','blocks_high'][(rep-26000)//16]
    return flag(rep)
def validate():
    pack=data_pack()
    for tag,reps in BATCHES:
        simulate(pack,[MAIN,LIMIT,WIDE],reps,tag)
if __name__=='__main__':validate()