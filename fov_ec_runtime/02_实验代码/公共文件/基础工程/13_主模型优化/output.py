from selected import POLICY,CONFIG,terminal
from screen import *
from conditional import score,load_duration
def data_pack():
    r=roster()
    with np.load(CACHE/'elapsed.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        forecast=f['score']
    return r,load(),slopes(r),forecast,load_duration(r)
def original():
    r,z,scale,forecast,duration=data_pack()
    d=read(POLICY)
    obs=extract(r,z,d,0,forecast);st=obs['st']
    aux=duration[np.searchsorted(W,st),np.arange(len(r))]
    p=terminal(obs,scale,aux)
    df=r[['ID1','ID2','row','ID3','valid','main','y','length','cut']].copy()
    df['old_stop']=r.stop;df['old_lost']=r.lost;df['original']=r.lin_refit
    df['stop']=st;df['lost']=obs['lost'];df['schedule_only']=obs['p'];df['candidate']=p
    df['old_pos']=r.lin_refit>=r.cut;df['new_pos']=p>=r.cut
    write(df,'原序逐轨.csv.gz')
if __name__=='__main__':original()