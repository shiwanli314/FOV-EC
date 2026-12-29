"""Measured turning, oscillation and edge-hitting features from the current prefix only."""
from common19 import *
from smooth18 import *
from common18 import CACHE18
def signature(x):
    n,w=x.shape[:2];assert w in ALL_W and np.isfinite(x).all()
    z=x[:,:,0]+1j*x[:,:,1];d=np.diff(z,axis=1);u=(z[:,12:]-z[:,2:-10])/10.
    a=np.cumsum(u[:,1:],axis=1);end=a[:,-1];peak=abs(a).max(1)
    m=lambda x:x.mean(1)
    vec=[];edge=lambda q:np.minimum.reduce([q.real,q.imag,639.-q.real,479.-q.imag])
    # Global/past radius of the smoothed track, center, and rotation.
    for segment in (a,a[:,-15:]):
        center=m(segment);v=segment-center[:,None]
        x0=v.real;y0=v.imag
        xx=m(x0*x0);yy=m(y0*y0);xy=m(x0*y0)
        anis=np.sqrt((xx-yy)**2+4*xy**2)/(xx+yy+.01)
        vec.extend([abs(center),abs(center)+abs(v[:,-1])-peak,abs(v[:,-1]),anis,abs(v).std(1)])
    for steps in (8,16,32):
        h=u[:,-steps:];t=h[:,1:]*h[:,:-1].conj();turn=np.angle(t)
        vel=m(h);rel=vel*end.conj()/(abs(end)+.01)
        omega=np.angle(m(t))
        phase=np.angle(h[:,1:]*h[:,:-1].conj()+.001)
        vec.extend([abs(vel),rel.real,abs(rel.imag),omega*rel.imag,abs(omega),m(abs(turn)),abs(m(turn)),
            np.abs(m(np.exp(1j*phase))),abs(vel)/(m(abs(h))+.01),m(abs(h)),m(np.abs(h-vel[:,None]))])
        for future in [12,119-w]:
            projected=vel*(future*np.exp(.5j*omega*(future+h.shape[1]))*np.sinc(omega*future/(2*np.pi)))
            vec.extend([(abs(end+projected)-peak)/(future+.01),np.tanh(edge(z[:,-1]+projected)/14)])
    for lag in [2,4,6,9,12,15]:
        c=d[:,:-lag].conj()*d[:,lag:]
        val=c[:,-14:];vec.extend([m(val.real),abs(m(val.imag)),abs(m(val))/(m(abs(val))+.01)])
    # Distinguish heading changes from oscillatory return paths.
    for q in [np.abs(d),np.abs(d.real),np.abs(u),np.abs(u+d[:,11:].real*(1+1j))]:
        s=q[:,-16:];b=q[:,:16]
        vec.extend([m(s)-m(b),s.std(1)-b.std(1),m(s[:,-4:])-m(s),m(s[:,-8:])-m(s[:,:8])])
    out=np.column_stack(vec).astype('f')
    assert np.isfinite(out).all()
    return out
def build():
    r=roster();xy=coordinates(r)
    with np.load(CACHE18/'kin.npz') as d:
        np.testing.assert_array_equal(r.row,d['row']);ix,w=d['ix'],d['w']
    result=None
    for size in ALL_W:
        for ids in np.array_split(np.flatnonzero(w==size),32):
            sig=signature(xy[ix[ids],:size])
            if result is None:result=np.empty((len(w),sig.shape[1]),dtype='f')
            result[ids]=sig
    np.savez(CACHE19/'motion.npz',ix=ix,w=w,signature=result,row=r.row.values)
    print(result.shape)
if __name__=='__main__':build()