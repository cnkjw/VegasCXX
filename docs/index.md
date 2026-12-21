# VegasCXX

VegasCXX computes multidimensional Monte Carlo integrals over finite boxes. It
combines a separable adaptive importance map with variance-based stratified
sampling. A run returns both the integral and its estimated sampling uncertainty.
Vector integrals use shared samples and report the covariance of their estimates.

```{admonition} Original VEGAS+ paper
G. Peter Lepage, “Adaptive Multidimensional Integration: VEGAS Enhanced”,
*J. Comput. Phys.* **439** (2021) 110386.
[arXiv:2009.05112](https://arxiv.org/abs/2009.05112) ·
[Journal article](https://doi.org/10.1016/j.jcp.2021.110386)
```

```{toctree}
:maxdepth: 2

guide
sampling
algorithm
api
validation
sampling-validation
```
