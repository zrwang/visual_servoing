"""
Closed-loop simulation: do THREE feature points actually regulate the full
6-DoF pose, and what depth knowledge is required?

State = the three feature points expressed in the (moving) camera frame, cx_i.
Rigid camera motion u=[v;w] (camera frame) evolves them by  eq.(13):
        d/dt cx_i = -v + [cx_i]_x w
Image point  y_i = pi(K cx_i),  depth z_i = (cx_i)_3,  ray r_i = K^{-1}[y_i;1].
Per-point image Jacobian (paper eqs. 8,14):
        ydot_i = L_i u,   L_i = [ -(1/z_i)B_i ,  B_i [r_i]_x ]   (2x6)
        B_i = [k1^T;k2^T] - y_i k3^T
Stacked L (6x6) is nonsingular for 3 non-collinear points.

We compare controllers:
  (P) pseudo-inverse, TRUE depth   u = -lam L^+  Dy            -> exact
  (T) transpose,      TRUE depth   u = -lam L^T  Dy            -> paper style
  (R) depth-INDEPENDENT: rotation from the depth-free block, translation with a
      CONSTANT wrong depth guess zc (shows the robustness band / why depth or
      adaptation is needed).
"""
import numpy as np
rng = np.random.default_rng(7)
def skew(a): return np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
K = np.array([[500.,0,320.],[0,500.,240.],[0,0,1.]]); cK=np.linalg.inv(K)
Ktop,k3 = K[:2,:], K[2,:]

def project(cx):  v=K@cx; return v[:2]/v[2]
def Bmat(y):      return Ktop-np.outer(y,k3)
def ray(y):       return cK@np.array([y[0],y[1],1.0])

def build_L(cxs, depth=None):
    rows=[]
    for i,cx in enumerate(cxs):
        y=project(cx); z=cx[2] if depth is None else depth[i]
        B=Bmat(y); r=ray(y)
        rows.append(np.hstack([-(1/z)*B, B@skew(r)]))
    return np.vstack(rows)

def run(ctrl, cxs0, cxs_star, dt=0.01, T=3000):
    cxs=[c.copy() for c in cxs0]
    ystar=np.hstack([project(c) for c in cxs_star])
    hist=[]
    for t in range(T):
        if any(c[2]<=0.05 for c in cxs) or not np.all(np.isfinite(np.array(cxs))):
            hist.append((np.inf,np.inf)); break          # left field of view / blew up
        y=np.hstack([project(c) for c in cxs]); Dy=y-ystar
        u=ctrl(cxs,Dy)
        if not np.all(np.isfinite(u)): hist.append((np.inf,np.inf)); break
        u=np.clip(u,-50,50)
        v,w=u[:3],u[3:]
        for i in range(len(cxs)):
            cxs[i]=cxs[i]+dt*(-v+skew(cxs[i])@w)
        pose_err=np.sqrt(sum(np.sum((cxs[i]-cxs_star[i])**2) for i in range(len(cxs))))
        hist.append((np.linalg.norm(Dy), pose_err))
        if hist[-1][0]<1e-6 and pose_err<1e-4: break
    return np.array(hist)

# three non-collinear world points seen by start & goal cameras -------------
cxs_star=[np.array([-0.10,-0.08,1.0]), np.array([0.12,-0.05,1.2]), np.array([0.02,0.11,1.1])]
# start pose: rotate+translate the goal points by a sizeable motion
ang=0.5; ax=np.array([0.3,0.8,0.5]); ax=ax/np.linalg.norm(ax)
Rcw=np.eye(3)+np.sin(ang)*skew(ax)+(1-np.cos(ang))*skew(ax)@skew(ax)
tcw=np.array([0.15,-0.12,0.25])
cxs0=[Rcw@c+tcw for c in cxs_star]

def ctrlP(cxs,Dy): L=build_L(cxs);          return -2.0*np.linalg.pinv(L)@Dy
def ctrlT(cxs,Dy): L=build_L(cxs);          return -8e-6*L.T@Dy   # transpose: tiny gain
def make_ctrlR(zc):
    def c(cxs,Dy):
        L=build_L(cxs,depth=[zc]*3)          # wrong CONSTANT depth in translation block
        return -2.0*np.linalg.pinv(L)@Dy
    return c

def start_min_eig(zc):
    L=build_L(cxs0); Lh=build_L(cxs0,depth=[zc]*3); M=L@np.linalg.pinv(Lh)
    return np.linalg.eigvalsh((M+M.T)/2).min()

def main():
    h0=run(ctrlP,cxs0,cxs_star,T=1)
    print(f"start image error = {h0[0,0]:.1f} px,  start pose error = {h0[0,1]:.3f} m")
    print(f"true per-point depths ~ {[round(c[2],2) for c in cxs0]}  (they DIFFER)")
    print("="*66)
    print("3 points, full 6-DoF, EXACT per-point depth Jacobian  u=-2 L^+ Dy :")
    h=run(ctrlP,cxs0,cxs_star)
    print(f"   final |Dy|={h[-1,0]:.2e} px   pose_err={h[-1,1]:.2e} m   "
          f"-> {'FULL 6-DoF REGULATION' if h[-1,1]<1e-2 else 'no'}")
    print("="*66)
    print("Same controller but depth-INDEPENDENT: translation block uses ONE")
    print("constant guess zc (rotation block is depth-free already).")
    print("  Vdot<0 needs sym(L Lhat^+) > 0 ; watch how thin the band is:")
    for zc in [0.5,0.8,1.0,1.2,1.25,1.5,2.0,4.0]:
        h=run(make_ctrlR(zc),cxs0,cxs_star)
        ok = "converged" if h[-1,0]<1e-2 else "DIVERGED/stuck"
        print(f"   zc={zc:>4}: start min-eig(sym LLh+)={start_min_eig(zc):+6.3f}  "
              f"final |Dy|={h[-1,0]:.1e}px  [{ok}]")
    print("="*66)
    print("Takeaway: 3 pts give full 6-DoF, but only the ROTATION block is")
    print("depth-free.  A single depth-independent translation gain cannot work")
    print("for points at different depths -> need per-point depth (known/")
    print("estimated) or online adaptation.  See report Section 3.")

if __name__=='__main__':
    main()
