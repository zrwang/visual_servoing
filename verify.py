"""
Numerical verification of the stability claims in
"Depth-Independent Velocity Controller for Eye-in-Hand Configurations".

We rebuild, from the paper's own equations, the matrix S in  Vdot = -Dy^T S Dy
for each controller, and test whether sym(S) = (S+S^T)/2 is positive definite
(the actual requirement for Vdot < 0).  We sweep many random, physically valid
camera / feature configurations.

Conventions (paper notation):
  K            camera intrinsics, rows k1^T,k2^T,k3^T
  cK = K^{-1}  ("calligraphic K", eq. 9)
  ybar_i       = [y_i; 1]            homogeneous image point
  r_i = cK ybar_i                    (= ^c x_i / ^c z_i, the back-projected ray)
  B_i = [k1^T;k2^T] - y_i k3^T       Model 2 interaction matrix (eq. 8)
  A_i = [k1^T;k2^T] - .5(y_i+yd_i)k3^T  Model 1 matrix (eq. 7)
  N_i = proj onto span(r_i) = null(B_i) = null([r_i]_x)   (eqs. 25 / 33)
  G_i = [-I ,  z_i [r_i]_x]          ^c xdot_i = G_i u           (eq. 14)
  H_i = [-1/z_i I , [r_i]_x]         Dydot_i  = B_i H_i u  (Model 2)
"""
import numpy as np
rng = np.random.default_rng(0)

def skew(a):
    return np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])

K = np.array([[500.,0,320],[0,500.,240],[0,0,1]])
cK = np.linalg.inv(K)
k_rows = K                       # k1,k2,k3 = rows of K
Ktop = K[:2,:]                   # [k1^T; k2^T]
k3 = K[2,:]

def rand_point():
    y  = np.array([rng.uniform(40,600), rng.uniform(40,440)])
    z  = rng.uniform(0.6, 3.0)
    return y, z

def proj(v):                     # orthogonal projector onto span(v)
    v = v.reshape(3,1)
    return (v@v.T)/(v.T@v)

def Bmat(y):  return Ktop - np.outer(y, k3)
def Amat(y,yd): return Ktop - 0.5*np.outer(y+yd, k3)
def ray(y):   return cK @ np.array([y[0],y[1],1.0])

def G(y,z):   return np.hstack([-np.eye(3),  z*skew(ray(y))])
def H(y,z):   return np.hstack([-(1/z)*np.eye(3), skew(ray(y))])

def min_sym_eig(S):
    return np.linalg.eigvalsh((S+S.T)/2).min()

# ----------------------------------------------------------------------------
# Section C : TWO points, Model 2   (controller eq. 34)
# ----------------------------------------------------------------------------
def model2_two(cfg, al=1.0, be=1.0):
    (y1,z1),(y2,z2) = cfg
    B1,B2 = Bmat(y1), Bmat(y2)
    r1,r2 = ray(y1), ray(y2)
    N1,N2 = proj(r1), proj(r2)
    BH = np.vstack([B1@H(y1,z1), B2@H(y2,z2)])          # 4x6
    Mp = np.block([[-al*N2, -al*N1],
                   [ be*skew(r1).T, be*skew(r2).T]])    # 6x6
    Bblk = np.block([[B1, np.zeros((2,3))],
                     [np.zeros((2,3)), B2]])            # 4x6
    S = BH @ Mp @ Bblk.T                                # 4x4
    return min_sym_eig(S)

# ----------------------------------------------------------------------------
# Section B : TWO points, Model 1   (controller eq. 26)
# ----------------------------------------------------------------------------
def model1_two(cfg, cfgd, al=1.0, be=1.0):
    (y1,z1),(y2,z2) = cfg
    (yd1,_),(yd2,_) = cfgd
    A1,A2 = Amat(y1,yd1), Amat(y2,yd2)
    r1,r2 = ray(y1), ray(y2)
    N1,N2 = proj(r1), proj(r2)
    AG = np.vstack([A1@G(y1,z1), A2@G(y2,z2)])          # 4x6
    M1 = np.block([[-al*np.eye(3), -al*np.eye(3)],
                   [ be*N2@skew(r1).T, be*N1@skew(r2).T]])
    Ablk = np.block([[A1, np.zeros((2,3))],
                     [np.zeros((2,3)), A2]])
    S = AG @ M1 @ Ablk.T
    return min_sym_eig(S)

# ----------------------------------------------------------------------------
# Section D : THREE points, Model 2, DRAFT controller eq. 42
#   top row of u :  [-aN2, -aN1, -a(N1+N2)]
# ----------------------------------------------------------------------------
def model2_three_draft(cfg, al=1.0, be=1.0):
    (y1,z1),(y2,z2),(y3,z3) = cfg
    B1,B2,B3 = Bmat(y1),Bmat(y2),Bmat(y3)
    r1,r2,r3 = ray(y1),ray(y2),ray(y3)
    N1,N2 = proj(r1), proj(r2)
    BH = np.vstack([B1@H(y1,z1), B2@H(y2,z2), B3@H(y3,z3)])     # 6x6
    Mp = np.block([[-al*N2, -al*N1, -al*(N1+N2)],
                   [ be*skew(r1).T, be*skew(r2).T, be*skew(r3).T]])  # 6x9
    Bblk = np.zeros((6,9))
    for i,B in enumerate([B1,B2,B3]):
        Bblk[2*i:2*i+2, 3*i:3*i+3] = B
    S = BH @ Mp @ Bblk.T                                        # 6x6
    return min_sym_eig(S)

# ----------------------------------------------------------------------------
# Section D : THREE points, Model 2, PROPOSED controller
#   point i translational term projected onto the span of the OTHER rays:
#       Nbar_i = proj( span{ r_j : j != i } )      (rank 2)
#   rotational term:  -b sum_i [r_i]_x^T B_i^T Dy_i
# ----------------------------------------------------------------------------
def proj_span(vs):                                  # projector onto span of columns
    M = np.array(vs).T
    return M @ np.linalg.pinv(M)

def model2_three_proposed(cfg, al=1.0, be=1.0):
    (y1,z1),(y2,z2),(y3,z3) = cfg
    Bs = [Bmat(y1),Bmat(y2),Bmat(y3)]
    rs = [ray(y1),ray(y2),ray(y3)]
    zs = [z1,z2,z3]
    ys = [y1,y2,y3]
    Nbar = [proj_span([rs[j] for j in range(3) if j!=i]) for i in range(3)]
    BH = np.vstack([Bs[i]@H(ys[i],zs[i]) for i in range(3)])    # 6x6
    # translational rows: u_v = a sum_i Nbar_i B_i^T Dy_i  ->  block row [a*Nbar_i]
    top = np.hstack([al*Nbar[i] for i in range(3)])             # 3x9
    bot = np.hstack([-be*skew(rs[i]).T for i in range(3)])      # 3x9
    # u = top_or_bot @ (Bblk^T Dy); but we defined S = BH @ Mp @ Bblk^T with u=-Mp(...)
    Mp = np.vstack([-top, -bot])                                # so that u=-Mp(Bblk^T Dy)
    Bblk = np.zeros((6,9))
    for i,B in enumerate(Bs):
        Bblk[2*i:2*i+2, 3*i:3*i+3] = B
    S = BH @ Mp @ Bblk.T
    return min_sym_eig(S)

# ----------------------------------------------------------------------------
def sweep(name, fn, need_desired=False, n=20000):
    worst = np.inf; nfail = 0
    for _ in range(n):
        cfg = [rand_point() for _ in range(fn.__code__.co_argcount and 3 or 3)]
        # build correct number of points
        if fn is model2_two or fn is model1_two:
            cfg = [rand_point(), rand_point()]
        else:
            cfg = [rand_point(), rand_point(), rand_point()]
        if need_desired:
            cfgd = [rand_point() for _ in cfg]
            m = fn(cfg, cfgd)
        else:
            m = fn(cfg)
        worst = min(worst, m)
        if m <= 1e-9: nfail += 1
    print(f"{name:42s}  worst min-eig(sym S) = {worst:+.3e}   "
          f"#(<=0) = {nfail}/{n}")
    return worst

print("="*78)
print("min-eig(sym S) > 0  means  Vdot < 0  (good).   <=0 means proof breaks.")
print("="*78)
sweep("C: two points, Model 2 (eq 34)",      model2_two)
sweep("B: two points, Model 1 (eq 26)",      model1_two, need_desired=True)
sweep("D: three points, Model 2 DRAFT (42)", model2_three_draft)
sweep("D: 3 pts, Model 2 naive single-proj fix", model2_three_proposed)
# ^ both 3-point Model-2 controllers fail: the single-projector cancellation
#   trick that works for n=2 provably cannot extend to n>=3 (see REVIEW.md 2.2).
