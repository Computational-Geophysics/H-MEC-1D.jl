# Linear stability of homogeneous yielding shear in the 1D two-phase layer,
# retaining the vertical momentum balance (sigma'_yy) and poroelastic storage.
import sympy as sp
s, q = sp.symbols('sigma q')
bd, al, B, k, ef, eta_phi, phi, m, p, c = sp.symbols('beta_d alpha B k eta_f eta_phi phi m p c', positive=True)
e, dpt, dpf = sp.symbols('e dpt dpf')
eta_s = phi*eta_phi
Q0 = p/(eta_phi*(1-phi))
dpe = dpt - dpf
dQ = (dpe - p*m*dpe)/(eta_phi*(1-phi))          # perturbed compaction rate
eqs = [
    sp.Eq(e, -bd*s*(dpt - al*dpf) - dQ),                        # solid mass
    sp.Eq(k/ef*q**2*dpf, al*bd*s*(dpt - dpf/B) + dQ),           # fluid mass + Darcy
    sp.Eq(dpt, c*eta_s*(e - m*dpe*Q0)),                         # y-momentum, sigma'_yy = c*eta_s*dvys/dy
]
A, _ = sp.linear_eq_to_matrix([eq.lhs - eq.rhs for eq in eqs], [e, dpt, dpf])
det = sp.factor(sp.simplify(A.det()))
sol = sp.solve(det, s)
print('roots:', [sp.simplify(r) for r in sol])
Lw = sp.Symbol('Lambda_w')
r = sp.simplify(sol[0].subs(m, (Lw+1)/p))
print('sigma(q) =', r)
# c -> 0 limit (no vertical momentum)
r0 = sp.simplify(sp.limit(r, c, 0))
print('c->0:', r0)
qc = sp.solve(sp.Eq(r, 0), q)
print('q_c^2 =', [sp.simplify(x**2) for x in qc])
