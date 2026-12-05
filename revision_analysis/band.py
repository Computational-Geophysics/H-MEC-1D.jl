"""Grid-independent band metrics from an H-MEC run directory.
gdot(y) = 2*EIIp on basic nodes; V_band = int gdot dy; h_q = width of the smallest
interval around the strain-rate peak that carries a fraction q of int gdot dy;
h_infl = original inflection measure (max |d gdot/dy| either side of the peak)."""
import numpy as np, sys
def load(d, every=1):
    yp=np.loadtxt(d+'/fault.txt'); y=0.5*(yp[:-1]+yp[1:])          # basic nodes y[1..Ny]
    E=np.loadtxt(d+'/EVO_EIIp.txt')[::every]; t=E[:,0]; g=2*E[:,2:]
    y=y[:g.shape[1]]
    return t,y,g
def widths(y,g):
    dy=np.gradient(y); ic=int(np.argmax(g)); tot=np.sum(g*dy)
    out={}
    for q in (0.5,0.9):
        lo=hi=ic; acc=g[ic]*dy[ic]
        while acc<q*tot:
            gl=g[lo-1]*dy[lo-1] if lo>0 else -1; gh=g[hi+1]*dy[hi+1] if hi<len(g)-1 else -1
            if gl>=gh: lo-=1; acc+=gl
            else: hi+=1; acc+=gh
        out[q]=y[hi]+dy[hi]/2-(y[lo]-dy[lo]/2)
    s=np.abs(np.diff(g)/np.diff(y)); ym=0.5*(y[1:]+y[:-1])
    it=np.argmax(s[:ic]) if ic>0 else 0; ib=ic+np.argmax(s[ic:])
    hin=abs(ym[ib]-ym[it])
    # mean grid step inside h50
    m=(y>y[ic]-out[0.5]/2)&(y<y[ic]+out[0.5]/2)
    return tot, g[ic], out[0.5], out[0.9], hin, (np.mean(dy[m]) if m.any() else dy[ic]), np.sum(m)
if __name__=='__main__':
    d=sys.argv[1]; t,y,g=load(d)
    for k in range(0,len(t),max(1,len(t)//40)):
        print('%.9e Vband=%.3e gmax=%.3e h50=%.3e h90=%.3e hinfl=%.3e dy_in=%.2e n_in=%d'%((t[k],)+widths(y,g[k])))
