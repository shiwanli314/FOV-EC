from search18 import *
FINALISTS=('prior','spare0','m2r1','m2r2','m2r3')
def prepare_dev():
    b=Bench();data=simulate18(b.pack,FINALISTS,PILOT,'dev')
    old=load17(POLICY)
    for key,arr in old.items():np.testing.assert_allclose(arr,data[BASELINE][key],atol=1.e-10,rtol=0)
if __name__=='__main__':prepare_dev()
