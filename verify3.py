"""
Why the paper's mechanism fails at n=3 for Model 2, and what fixes it.

KEY STRUCTURAL FACT (proved in the report):
  With V = 1/2 sum |Dy_i|^2 (Model 2), the translational part of Vdot is
      -p^T v ,   p = sum_i (1/z_i) B_i^T Dy_i        (unknown depths z_i)
  For -p^T v <= 0 to hold for ALL z_i>0 with v = sum_j C_j B_j^T Dy_j,
  every cross term must vanish:  B_i C_j B_j^T = 0  for all i != j.
  For n=2 this is solvable (C_1=N_2, C_2=N_1).  For n>=3 it forces C_j=0.
  => Model 2 cannot be extended to n>=3 by this mechanism.

FIX:  use Model 1 (the symmetrised model, eq.7) with the depth-WEIGHTED
      Lyapunov function  V = 1/2 sum z_i |Dy_i|^2 .  Then the depth migrates
      OUT of the translational coupling (it becomes depth free) and into the
      rotational coupling as a positive scalar multiplying a PSD term, so the
      sign is preserved for any z_i>0.  We test this below for n=3.
"""
import numpy as np
rng = np.random.default_rng(1)

def skew(a): return np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
K   = np.array([[500.,0,320],[0,500.,240],[0,0,1]]); cK=np.linalg.inv(K)
Ktop, k3 = K[:2,:], K[2,:]
def Amat(y,yd): return Ktop - 0.5*np.outer(y+yd,k3)
def ray(y):   return cK@np.array([y[0],y[1],1.0])
def G(y,z):   return np.hstack([-np.eye(3), z*skew(ray(y))])
def proj(v):  v=v.reshape(3,1); return (v@v.T)/(v.T@v)
def proj_span(vs): M=np.array(vs).T; return M@np.linalg.pinv(M)
def rp(): return np.array([rng.uniform(40,600),rng.uniform(40,440)]), rng.uniform(.6,3.)
def mse(S): return np.linalg.eigvalsh((S+S.T)/2).min()

# ---- Model 1, THREE points.  V = 1/2 sum z_i |Dy_i|^2 ----------------------
# Vdot = sum Dy_i^T A_i ^cxdot_i = Dy^T (AG) u,  u = -M1 A^T Dy
#   translational top row : [-aI,-aI,-aI]      -> v = a sum_i A_i^T Dy_i
#   rotational  bottom row: column i = b * Pbar_i [r_i]_x^T   (Pbar_i chosen below)
def model1_three(cfg, cfgd, al, be, mode):
    pts=[(cfg[i],cfgd[i]) for i in range(3)]
    A=[Amat(cfg[i][0],cfgd[i][0]) for i in range(3)]
    r=[ray(cfg[i][0]) for i in range(3)]
    z=[cfg[i][1] for i in range(3)]
    N=[proj(r[i]) for i in range(3)]
    AG=np.vstack([A[i]@G(cfg[i][0],z[i]) for i in range(3)])      # 6x6
    Ablk=np.zeros((6,9))
    for i in range(3): Ablk[2*i:2*i+2,3*i:3*i+3]=A[i]
    if mode=="otherspan":      # Pbar_i = proj onto span of other two rays (rank2)
        Pbar=[proj_span([r[j] for j in range(3) if j!=i]) for i in range(3)]
    elif mode=="sumN":         # Pbar_i = N_j + N_k  (j,k != i)
        Pbar=[sum(N[j] for j in range(3) if j!=i) for i in range(3)]
    elif mode=="none":         # no projector (Pbar=I) -> expect failure
        Pbar=[np.eye(3)]*3
    top=np.hstack([-al*np.eye(3)]*3)                              # 3x9
    bot=np.hstack([be*Pbar[i]@skew(r[i]).T for i in range(3)])    # 3x9
    M1=np.vstack([top,bot])
    S=AG@M1@Ablk.T
    return mse(S)

def sweep(name, mode, al=1.0, be=1.0, n=30000):
    worst=np.inf; nf=0
    for _ in range(n):
        cfg=[rp() for _ in range(3)]; cfgd=[rp() for _ in range(3)]
        m=model1_three(cfg,cfgd,al,be,mode)
        worst=min(worst,m); nf+= (m<=1e-9)
    print(f"{name:46s} worst min-eig={worst:+.3e}  #(<=0)={nf}/{n}")

print("Model 1, THREE points, depth-weighted V=1/2 sum z_i|Dy_i|^2")
print("-"*72)
sweep("rot proj = span(other rays)  [otherspan]","otherspan")
sweep("rot proj = N_j+N_k           [sumN]","sumN")
sweep("rot proj = I (no projector)  [none]","none")
print()
# sensitivity to gains: translational gain alpha large vs rotational beta
for al,be in [(1,1),(5,1),(1,5),(20,1),(1,20)]:
    worst=np.inf
    for _ in range(8000):
        cfg=[rp() for _ in range(3)]; cfgd=[rp() for _ in range(3)]
        worst=min(worst, model1_three(cfg,cfgd,al,be,"otherspan"))
    print(f"  alpha={al:>2}, beta={be:>2}  ->  worst min-eig = {worst:+.3e}")
