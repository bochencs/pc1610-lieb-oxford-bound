# PC-1610: Certified Lower Bound on the Two-Particle Coulomb Lieb–Oxford Constant

## Result

Using a 1024-shell radial density on $[0, 1]$ with its antipodal quantile coupling $(X, Y) = (q(T)\omega,\; -q(2 - T)\omega)$, we certify the lower bound
$$\frac{\Lambda_2}{A_3} \ge 1.7013605406392474 \qquad (\text{upper enclosure } 1.7013605443657414)$$
where $A_3 = \frac{3}{4}(3/\pi)^{1/3}$. This strictly exceeds the published record $\Lambda_2 / A_3 > 1.701052$ of Seidl, Vučković, and Gori-Giorgi (2016) by $+3.085 \times 10^{-4}$ (**L3**).

## Method

1. Discretize $[0, 1]$ into $N = 1024$ concentric shells on the power-law grid $r_i = (i / 1024)^{1.8}$.
2. Maximize the dimensionless trial functional $B(\rho, P) = (H(\rho) - W_P) / (A_3 J(\rho))$ in two stages: first via Powell and Nelder–Mead optimization over a 16-term core/tail log-density basis, then via Powell refinement over a 23-mode cosine and singular core/tail perturbation basis at 16,384-point quadrature.
3. Quantize radii and shell masses to exact $10^{-12}$ integer ticks summing to $2 \times 10^{12}$.

## Files

- `submission/shells.json` — 1024-shell integer-tick radial density.
- `solve.py` — standalone script that reproduces `submission/shells.json`.
- `check_output.txt` — verifier JSON verdict.

## Verification

```bash
python3 solve.py
python3 -I /path/to/PC-001610/tests/verifier/check.py submission
```

## Reference

- M. Seidl, S. Vučković, and P. Gori-Giorgi, *Molecular Physics* **114**, 1076 (2016), DOI: `10.1080/00268976.2015.1136440` ([arXiv:1508.01715](https://arxiv.org/abs/1508.01715), Sec. III.3 Eq. (66) and Eqs. (10)–(12)).
