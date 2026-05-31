# Review — *Depth‑Independent Velocity Controller for Eye‑in‑Hand Configurations*

Scope of the request:

1. **Is the two‑feature‑point problem solved properly?**
2. **How should the three‑feature‑point, 6‑DoF problem be solved?**

Every algebraic claim below was re‑derived by hand and then checked numerically
over 20k–30k random, physically valid camera/feature configurations
(`verify.py`, `verify3.py`, `verify_deg.py`) plus a full closed‑loop
simulation (`sim.py`). Run them with `python3 <file>`.

Notation (paper’s): `K` intrinsics with rows `k1ᵀ,k2ᵀ,k3ᵀ`; `𝒦=K⁻¹`;
`ȳ=[yᵀ 1]ᵀ`; ray `a_i = 𝒦ȳ_i` (so `ᶜx_i = ᶜz_i a_i`);
`B_i=[k1ᵀ;k2ᵀ]−y_i k3ᵀ` (Model 2); `A_i=[k1ᵀ;k2ᵀ]−½(y_i+y_{d,i})k3ᵀ` (Model 1);
`N_i = I − [a_i]ₓ⁺[a_i]ₓ = I − B_iᵀB_i⁺` = orthogonal projector onto
`span(a_i)`; `[·]ₓ` is the skew/cross matrix; `u=[ᶜv_c; ᶜω_c]`.

Identities used repeatedly (all verified): `K𝒦=I ⇒ k_mᵀa_i=(ȳ_i)_m`, hence
`B_i a_i = 0`, `A_i a_i = ½Δy_i`, `null(B_i)=null([a_i]ₓ)=span(a_i)`, and
`[a_i]ₓ N_i = 0`, `B_i N_i = 0`. The modeling (1)–(14) and the symmetrising
"½" trick in (7) are correct.

---

## 1. Two feature points

### 1.1 Model 2 (Section C, eqs. 29–38) — **correct and rigorous** ✅

With `V=½Σ|Δy_i|²`, `V̇ = −Δyᵀ 𝓑 Q′ 𝓑ᵀ Δy`, and `𝓑Q′𝓑ᵀ` splits into

* an **α (translational) part** that is block‑diagonal
  `diag( (α/ᶜz₁)B₁N₂B₁ᵀ , (α/ᶜz₂)B₂N₁B₂ᵀ )` — the off‑diagonal blocks vanish
  because `B₁N₁=0`, `B₂N₂=0` (this is the whole point of the null‑space
  projectors); and
* a **β (rotational) part** `βRRᵀ ⪰ 0`, `R=[B₁[a₁]ₓ; B₂[a₂]ₓ]`.

The Schur‑complement argument (37)–(38) is essentially a valid proof. Filling
in the one missing line: the (1,1) block `βB₁[a₁]ₓ[a₁]ₓᵀB₁ᵀ ≻ 0` (because
`B₁[a₁]ₓ` has rank 2), and its **Schur complement reduces to**

```
β·u uᵀ + (α/ᶜz₂)·v vᵀ ,   u = B₂(a₂×a₁),   v = B₂ a₁ .
```

`u` and `v` are **linearly independent whenever `a₁ ∦ a₂`** (i.e. the two image
points are distinct): any dependence `c₁(a₂×a₁)+c₂a₁ ∈ null(B₂)=span(a₂)`
forces `c₁=c₂=0` since `{a₁,a₂,a₂×a₁}` is a basis. Therefore the Schur
complement is strictly `≻0` and **`V̇<0` for every distinct pair of points in
front of the camera.** The α‑(null‑space)‑term supplies exactly the one rank‑1
direction the β‑term is missing — an elegant and *correct* construction.

*Numerics:* worst `min‑eig(sym S)= +0.41` over 20 000 configs, **0 failures**.

*Nit to add to the paper:* state the standing assumptions explicitly — points
distinct (`a_i` pairwise independent) and `ᶜz_i>0` (points remain in the FoV).
Under them, Section C is solved properly.

### 1.2 Model 1 (Section B, eqs. 21–28) — **the proof has a real gap** ⚠️

Here `V̇ = −Δyᵀ (A Q Aᵀ) Δy` with

```
A Q Aᵀ = α·[A₁;A₂][A₁;A₂]ᵀ  +  β·diag(A₁S₁A₁ᵀ, A₂S₂A₂ᵀ),
S_i = ᶜz_i [a_i]ₓ N_j [a_i]ₓᵀ ⪰ 0   (j≠i).
```

This is a **sum of two PSD matrices**, so `AQAᵀ ⪰ 0` *always* → `V̇ ≤ 0`
always (stability i.s.L. is fine). But the paper asserts **negative
definite**, justified only by *"the eigenvalues … are nonzero calculated by
Wolfram Mathematica."* That is not a proof, and it is **not always true**:

* the **α‑part has rank ≤ 3** (it is `α[A₁;A₂][A₁;A₂]ᵀ`, a `4×4` Gram matrix
  of a `4×3` factor), so it alone leaves a ≥1‑dim null space;
* `AQAᵀ` is **singular** (⇒ `∃ Δy≠0` with `V̇=0`, i.e. *only* negative
  semidefinite) **exactly when**

  ```
  g := (m₁×m₂)·(a₁×a₂) = 0 ,   a_i=𝒦ȳ_i ,  m_i=𝒦·½(ȳ_i+ȳ_{d,i}).
  ```

`verify_deg.py` exhibits a completely ordinary **in‑frame** example where this
triggers:

```
y₁=(250,200)  y₂=(430,300)   yd₁=(350,320)  yd₂≈(181,200)   ᶜz=(1.1,1.4)
  ⇒ g≈0  and  min‑eig(AQAᵀ) ≈ 4·10⁻¹¹  (numerically singular)
```

So the controller is **not** negative definite there. *Numerics confirm the
direction:* across 20 000 random configs `AQAᵀ` is always `⪰0` but the worst
`min‑eig` is `+4·10⁻⁵` (≈0), four orders of magnitude smaller than Model 2 —
i.e. it grazes singularity routinely.

**Why it usually still works:** near the goal `m_i→a_i`, so
`g→(a₁×a₂)·(a₁×a₂)=|a₁×a₂|²>0`; the degenerate set is measure‑zero and far
from convergence. So the controller is **locally asymptotically stable**, and
the Mathematica check almost certainly evaluated a *generic* symbolic point and
never hit the zero set.

**How to fix the claim (pick one):**

* replace the eigenvalue hand‑wave with a **Schur‑complement proof** in the
  style of Section C (the cleaner route), or
* **downgrade the statement** to *local* asymptotic stability plus a stated
  non‑degeneracy assumption `g≠0`, and invoke **LaSalle** to handle the
  semidefinite set, or
* restrict to a stated FoV/configuration set on which `g≠0` is guaranteed.

### 1.3 A caveat that applies to *both* two‑point cases

Two points give **4 image constraints for a 6‑DoF camera**. `Δy→0` therefore
does **not** imply pose convergence — a 2‑DoF manifold of poses realises the
same image. The `βN_i` null‑space terms are exactly the redundancy‑resolution
that keeps the extra DoF from disturbing the image task, but the theorems
prove *image‑error* convergence only. Worth stating explicitly.

---

## 2. Three feature points, 6 DoF

### 2.1 The draft controller (eq. 42) does **not** work ❌

Expanding `V̇` for (42) (the column‑3 entry `−α(N₁+N₂)` in the translational
row), the translational part of `𝓑Q″𝓑ᵀ` keeps **non‑vanishing, depth‑weighted,
non‑symmetric cross blocks**:

```
(k=1,j=3): −(α/ᶜz₁)Δy₁ᵀB₁N₂B₃ᵀΔy₃        (k=3,j=1): −(α/ᶜz₃)Δy₃ᵀB₃N₂B₁ᵀΔy₁
(k=2,j=3): −(α/ᶜz₂)Δy₂ᵀB₂N₁B₃ᵀΔy₃        (k=3,j=2): −(α/ᶜz₃)Δy₃ᵀB₃N₁B₂ᵀΔy₂
```

These are transposes in the `B`’s but carry **different depths** (`1/ᶜz₁` vs
`1/ᶜz₃`, …), so the symmetric part is **indefinite**. *Numerics:* `sym(S)` is
**not PD in 20 000 / 20 000 configs** (worst `min‑eig ≈ −2·10⁴`). The draft is
not a valid controller.

### 2.2 Why the paper’s mechanism *cannot* be pushed to n ≥ 3 (the core issue)

**Lemma.** With `V=½Σ|Δy_i|²`, the translational part of `V̇` is `−pᵀv`,
`p=Σ_i (1/ᶜz_i)B_iᵀΔy_i` (unknown depths). For a controller
`v=Σ_j C_j B_jᵀΔy_j` to give `−pᵀv ≤ 0` **for all `ᶜz_i>0`** (treating the
`1/ᶜz_i` as independent positive weights), every cross term must vanish:

```
B_i C_j B_jᵀ = 0   for all i ≠ j.
```

* `n=2`: solvable — `C₁=N₂, C₂=N₁` (uses `B₁N₁=0`). ← this is Section C.
* `n≥3`: for a fixed `j`, the two constraints `i≠j` force `C_j` onto
  `∩_{i≠j} null(B_i)=∩_{i≠j} span(a_i)={0}`, i.e. **`C_j=0`.** No non‑trivial
  depth‑independent translational controller of this form exists.

The same obstruction hits **Model 1** in the *rotational* block (there the
unknown `ᶜz_i` multiplies the rotation term). I tried the natural Model‑1
three‑point extensions (`verify3.py`, projector = span of the other rays, or
`N_j+N_k`, with depth‑weighted `V`): **all fail in ≈100% of configs.**

**Root cause (one sentence):** in the image Jacobian
`L_i=[−(1/ᶜz_i)B_i ,  B_i[a_i]ₓ]`, *only the rotation block is depth‑free*; the
translation block carries `1/ᶜz_i`, and with three points at **different**
depths no single depth‑independent gain can sign‑definitise it. The
single‑projector cancellation that makes n=1,2 work is a coincidence of small
n, not a method that scales.

### 2.3 What actually solves it — recommendations

Three points give **6 image constraints = 6 DoF**, so full pose regulation *is*
achievable; the only real obstacle is the translational depth. In rough order
of how cleanly they fit this paper:

1. **Known / measured per‑point depth → full square Jacobian (recommended,
   simplest correct result).** For 3 non‑collinear points `L∈ℝ⁶ˣ⁶` is
   nonsingular; `u = −λL⁻¹Δy` (or `−λL⁺Δy`) gives `Δẏ=−λΔy` → exponential
   convergence of all six coordinates *and* the pose. **Demonstrated** in
   `sim.py`: from `445 px / 1.1 m` error to `|Δy|≈4·10⁻¹³ px`, full 6‑DoF
   regulation. Depth from RGB‑D, stereo, or a structure estimate. The same
   `sim.py` shows that replacing depth by a *single constant guess* `zc`
   destabilises almost immediately (the PD margin `sym(LL̂⁺)>0` is razor‑thin
   and lost within ~24 steps) — concrete evidence for §2.2.

2. **Adaptive depth‑independent interaction matrix (the established route for
   uncalibrated/unknown‑depth 6‑DoF IBVS — Liu, Wang, Cheah, et al.).** The
   depth‑independent interaction matrix is *designed* so the unknown
   scene/depth parameters enter **linearly**. Keep `ω` from the depth‑free
   block, drive `v` with an **estimated** depth `ẑ_i`, and add a parameter
   update law with the augmented Lyapunov function
   `V = ½Σ|Δy_i|² + ½ θ̃ᵀΓ⁻¹θ̃` (`θ̃` = depth/structure estimation error).
   This is the theoretically satisfying way to keep "depth‑independence" while
   getting a global proof at n≥3; it is exactly how the framework this paper
   builds on handles three points and full 6‑DoF.

3. **2.5‑D / partitioned hybrid (Malis–Chaumette).** Recover rotation from a
   homography/essential decomposition and decouple it from translation; the
   translation loop then uses a depth‑independent image error. Larger
   convergence domain and avoids the classic image‑space local minima.

4. **Conditioning / feature choice.** Even with exact depth, 3‑point IBVS keeps
   the well‑known IBVS pathologies (ill‑conditioned `L`, "camera retreat",
   local minima). Using ≥4 well‑spread points or image‑moment features improves
   `cond(L)` and robustness.

**Bottom line for §2.4:** a *pure* Lyapunov, depth‑independent, no‑estimation
result for n=3 is **not** attainable by the null‑space construction (§2.2). The
honest provable statements are: *local* AS with the full (depth‑using)
Jacobian, or *global* convergence via option 2 (adaptation) or option 3
(hybrid). I’d steer Section D toward option 1 for the clean 6‑DoF result and
option 2 for the depth‑independent story.

---

## 3. Checklist for the authors

| Item | Status |
|------|--------|
| Modeling (1)–(14), Model‑1/2 derivations | ✅ correct |
| Two points, Model 2 (Sec C) | ✅ correct; add "distinct points, `ᶜz_i>0`" assumptions |
| Two points, Model 1 (Sec B) "negative definite" | ⚠️ only `≤0` in general; semidefinite on `g=0` (in‑frame example given). Re‑prove via Schur, or claim local AS + non‑degeneracy + LaSalle |
| State that 2 pts ⇒ image‑error (not pose) convergence | ➕ add |
| Three points, draft (42) | ❌ indefinite `V̇` (100% of random configs) |
| Three points, correct design | use known/estimated depth (square `L`) and/or adaptive depth‑independent interaction matrix; 2.5‑D as robust alternative |

## 4. Reproduce

```
python3 verify.py       # 2‑pt Model 2 (always PD) ; 2‑pt Model 1 (grazes 0) ; 3‑pt (42) fails
python3 verify3.py      # Model‑1 three‑point extensions also fail (structural obstruction)
python3 verify_deg.py   # explicit in‑frame config where 2‑pt Model 1 is only semidefinite
python3 sim.py          # 3 pts regulate full 6‑DoF with depth; constant‑depth band is razor‑thin
```
