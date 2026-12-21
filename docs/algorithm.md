# Algorithm and statistical output

G. Peter Lepage introduced VEGAS+ in “Adaptive Multidimensional Integration:
VEGAS Enhanced”, *J. Comput. Phys.* **439** (2021) 110386. Section 2 reviews
adaptive importance sampling, and Section 3 describes how VEGAS+ adds adaptive
stratified sampling. [arXiv:2009.05112](https://arxiv.org/abs/2009.05112) ·
[Journal article](https://doi.org/10.1016/j.jcp.2021.110386)

## Importance sampling

For a $D$-dimensional physical box, each coordinate $x_d(y_d)$ is a
piecewise-linear function of a unit coordinate $y_d$. The bins all have width
$1/N_d$ in $y_d$. The physical bin widths are trained independently along the
axes. Within a bin, the one-dimensional Jacobian is $N_d\Delta x_d$. Multiplying
these factors gives the Jacobian $J(y)$ and the transformed integrand
$g(y) = J(y)f(x(y))$.

After an adaptive iteration, VegasCXX averages $g^2$ in each bin, smooths the
averages with their neighbors, applies the logarithmic damping controlled by
`alpha`, and redistributes the bin edges to equalize the resulting scores.
For a box constructed directly from limits, the automatic resolution is based
on the evaluation budget and capped at 1000 bins per axis. The separable map
works well for axis-aligned structures. Correlated peaks can leave regions
with dense sampling even where the integrand is small.

## Adaptive stratification

VEGAS+ subdivides the unit-coordinate box into cells of equal volume $V_h$.
It samples uniformly within each cell. Every cell receives at least two
evaluations so that its variance can be estimated. When previous deviations
are available, up to `adaptive_fraction` of the budget is distributed in
proportion to $s_h^\beta$, where $s_h$ is the estimated within-cell standard
deviation of the transformed integrand. Integer apportionment uses precisely
the requested number of evaluations per iteration.

When balancing a layout for $N$ evaluations, the default maximum cell
count is $\max(1,\lfloor(N-\lfloor N a\rfloor)/2\rfloor)$, with
$a$ equal to `adaptive_fraction` if `beta > 0` and zero otherwise.
VegasCXX starts with the largest equal count per axis that fits, then adds
one cell along each successive axis while the product fits. A new layout
has no learned deviations. The allocator divides the budget evenly and
gives the first cells one extra sample each until the remainder is spent.
The [production policy](guide.md#production-stratification) controls when
the integrator reuses the existing layout and deviations.

Let $n_h$ be the number of points in cell $h$, $\bar g_h$ its sample mean, and
$S_h$ its unbiased sample covariance matrix. The iteration estimate and its
covariance are

$$
\hat I = \sum_h V_h \bar g_h, \qquad
C = \sum_h \frac{V_h^2}{n_h} S_h.
$$

These equations also apply to signed integrands and vectors. Each cell uses an
online centered covariance update. Batch boundaries can fall within a cell
without changing its moments. Both adaptive mechanisms use the same component
of a vector integrand. Choose a component whose support covers the structures
important to the other outputs.

See also the [Python vegas algorithm documentation](https://vegas.readthedocs.io/en/latest/background.html).

## Combining iterations

With adaptation enabled, the result uses inverse covariance weights. For
full-rank covariance matrices $C_k$, the covariance of the combined estimate
is $(\sum_k C_k^{-1})^{-1}$. For correlated components the combination also
uses the off-diagonal elements. The implementation rescales components when
forming the weights and uses the numerically resolved covariance modes for
rank-deficient results. A component with a mixture of zero and positive
iteration variances selects equal weighting for that call. This prevents a
sample that missed the support entirely from receiving infinite weight.

With adaptation frozen, the combined mean is the arithmetic mean of the
iteration estimates and the combined covariance is $\sum_k C_k/K^2$, where
$K$ is the number of iterations. This avoids weighting production estimates
by variances estimated from the same samples and follows the Python
`adapt=False` convention.

`chi_square` measures disagreement between iteration estimates. For an adaptive
weighted result it uses each iteration's precision matrix. For an equally
weighted result it uses the average iteration covariance. `q` is the upper
tail of the chi-square distribution for the reported `degrees_of_freedom`.
It is NaN when the degrees of freedom are zero, as for a single iteration or
an exactly constant estimate. An unusually small Q is a reason to inspect the
iteration history. A small reported error alone provides little assurance
when a very narrow or discontinuous region has gone unsampled.
