
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures
import numpy as np, sys
from scipy.optimize import brentq
d=RUNS+'/'
L=0.05; phi=0.01; C=5e6; mu=0.3; a=0.03; k=1e-18; ef=1e-3; G=3e10; bs=2.5e-11; bf=4e-10
bd=(phi/G+bs)/(1-phi); al=1-bs/bd; B=(bd-bs)/(bd-bs+phi*(bf-bs)); c=4/3.
def load(m):
    D=np.loadtxt(d+f'LSA_num_m{m}/EVO_data.txt'); t=D[:,0]
    pf=np.loadtxt(d+f'LSA_num_m{m}/EVO_press_flu.txt')[:,2:]
    pe=np.loadtxt(d+f'LSA_num_m{m}/EVO_press_eff.txt')[:,2:]
    eta=np.loadtxt(d+f'LSA_num_m{m}/EVO_viscosity.txt')[:,2:]
    yp=np.loadtxt(d+f'LSA_num_m{m}/fault.txt')
    return t,pf,pe,eta,yp
t0,pf0,pe0,eta0,yp=load(0)
n=pf0.shape[1]; y=yp[:n]
inner=(y>0)&(y<L)
def sigma_theory(q,p,eta_s,maxwell=True):
    eta_phi=eta_s/phi; m=mu/(a*(C+mu*p))
    Q0=p/(eta_phi*(1-phi))
    def det(s):
        eve = eta_s*G/(G+eta_s*s) if maxwell else eta_s
        # unknowns e, dpt, dpf ; dQ = (1-m p) dpe/(eta_phi(1-phi))
        f=(1-m*p)/(eta_phi*(1-phi))
        A=np.array([[1, bd*s+f, -al*bd*s-f],
                    [0, -al*bd*s-f, k/ef*q*q+al*bd*s/B+f],
                    [-c*eve, 1+c*eta_s*m*Q0, -c*eta_s*m*Q0]])
        return np.linalg.det(A)
    # largest real root: scan
    ss=np.concatenate([-np.logspace(6,-3,400),np.logspace(-3,6,400)])
    v=[det(s) for s in ss]; roots=[]
    for i in range(len(ss)-1):
        if np.sign(v[i])!=np.sign(v[i+1]): roots.append(brentq(det,ss[i],ss[i+1]))
    return roots
rows=[]
MODES=[4,8,12,16,17,20,24,32]
W0,W1=1.0e-3,4.0e-3
for m in MODES:
    t,pf,pe,eta,_=load(m)
    q=m*np.pi/L; mode=np.sin(q*y)
    A=[]
    for k_,tt in enumerate(t):
        base=np.array([np.interp(tt,t0,pf0[:,j]) for j in range(n)])
        dpf=(pf[k_]-base)
        A.append(np.sum(dpf[inner]*mode[inner])/np.sum(mode[inner]**2))
    A=np.array(A)
    w=(t>W0)&(t<W1)   # fixed window chosen before inspecting growth
    g=np.polyfit(t[w],np.log(np.abs(A[w])),1)[0]
    tm=t[w].mean(); jc=n//2
    p=np.interp(tm,t0,pe0[:,jc]); es=np.interp(tm,t0,eta0[:,jc])
    Lw=mu*p/(a*(C+mu*p))-1; qc=np.sqrt(Lw*ef/((es/phi)*k*(1-phi+c*phi)))
    Sp=al*bd/B
    ss=(-k*q*q/ef + Lw/((es/phi)*(1-phi)))/Sp
    def near(r): return min(r,key=lambda x:abs(x-ss)) if r else np.nan
    st=near(sigma_theory(q,p,es)); st0=ss
    rows.append((m,q,g,st,st0,qc,A[0],A[w][-1]))
    print('m=%2d q=%7.1f  sigma_num=%8.2f  sigma_full=%8.2f  sigma_eq26=%8.2f  q_c=%7.1f  A0=%.3g Aend=%.3g'%rows[-1])
np.savetxt(os.path.dirname(os.path.abspath(__file__))+'/lsa_growth.txt',np.array(rows),header='mode q[1/m] sigma_num[1/s] sigma_full(ymom+maxwell) sigma_eq26(code storage) q_c[1/m] A0 A_end')
print('alpha,B,bd',al,B,bd, 'base p,eta at tm', p, es)
