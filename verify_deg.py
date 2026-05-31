"""
Exhibit a concrete TWO-point Model-1 configuration where the paper's claim
"Vdot is negative definite" FAILS (only negative SEMIdefinite).

AQA^T = a*[A1;A2][A1;A2]^T + b*diag(A_i S_i A_i^T)  is a sum of PSD matrices,
so it is ALWAYS >=0 (Vdot<=0 -> stability i.s.L. always holds).  It is
SINGULAR (=> exists Dy!=0 with Vdot=0, so NOT negative definite) exactly when
        g := (m1 x m2) . (a1 x a2) = 0,
   a_i = cK [y_i;1]   (current-pixel ray)
   m_i = cK [mu_i;1]  (midpoint-pixel ray, mu_i = (y_i+yd_i)/2)
We scan the midpoint pixel mu_2 to drive g through 0 and watch min-eig -> 0.
"""
import numpy as np
def skew(a): return np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
K=np.array([[500.,0,320],[0,500.,240],[0,0,1]]); cK=np.linalg.inv(K)
Ktop,k3=K[:2,:],K[2,:]
def Amat(y,yd): return Ktop-0.5*np.outer(y+yd,k3)
def ray2(p): return cK@np.array([p[0],p[1],1.0])      # ray of a pixel p
def proj(v): v=v.reshape(3,1); return (v@v.T)/(v.T@v)
def G(y,z): return np.hstack([-np.eye(3),z*skew(ray2(y))])

def min_eig(y1,y2,mu1,mu2,z1,z2,al=1.,be=1.):
    yd1,yd2=2*mu1-y1, 2*mu2-y2
    A1,A2=Amat(y1,yd1),Amat(y2,yd2); r1,r2=ray2(y1),ray2(y2)
    N1,N2=proj(r1),proj(r2)
    AG=np.vstack([A1@G(y1,z1),A2@G(y2,z2)])
    M1=np.block([[-al*np.eye(3),-al*np.eye(3)],
                 [be*N2@skew(r1).T, be*N1@skew(r2).T]])
    Ablk=np.block([[A1,np.zeros((2,3))],[np.zeros((2,3)),A2]])
    S=AG@M1@Ablk.T
    return np.linalg.eigvalsh((S+S.T)/2).min()

def gval(y1,y2,mu1,mu2):
    a1,a2,m1,m2=ray2(y1),ray2(y2),ray2(mu1),ray2(mu2)
    return float(np.dot(np.cross(m1,m2),np.cross(a1,a2)))

y1,y2 =np.array([250.,200.]),np.array([430.,300.])
mu1   =np.array([300.,260.]); z1,z2=1.1,1.4

# 1-D scan of mu2_x over a wide range (pixels may fall outside the sensor; that
# just means the *desired* image point is far -- still a valid math config)
print(f"{'mu2_x':>9} {'g':>12} {'min-eig(sym AQA^T)':>22}")
xs=np.linspace(-4000,1500,28); prev=None; bracket=None
for xx in xs:
    mu2=np.array([xx,250.]); g=gval(y1,y2,mu1,mu2); me=min_eig(y1,y2,mu1,mu2,z1,z2)
    mark=""
    if prev is not None and prev[1]*g<0: mark=" <== g crosses 0"; bracket=(prev[0],xx)
    print(f"{xx:9.1f} {g:12.5f} {me:22.4e}{mark}"); prev=(xx,g)

if bracket:
    lo,hi=bracket
    for _ in range(80):
        mid=(lo+hi)/2
        if gval(y1,y2,mu1,np.array([lo,250.]))*gval(y1,y2,mu1,np.array([mid,250.]))<=0: hi=mid
        else: lo=mid
    mu2=np.array([(lo+hi)/2,250.])
    print(f"\nAt g=0  (mu2_x={mu2[0]:.4f}):  g={gval(y1,y2,mu1,mu2):+.2e}   "
          f"min-eig(sym AQA^T)={min_eig(y1,y2,mu1,mu2,z1,z2):.4e}")
    print("=> AQA^T is singular: a direction Dy!=0 gives Vdot=0.  The closed loop")
    print("   is only negative SEMIdefinite there, contradicting 'negative")
    print("   definite'.  (Generic configs are fine; this is a measure-zero set,")
    print("   but it shows the Mathematica eigenvalue claim is not a proof.)")
