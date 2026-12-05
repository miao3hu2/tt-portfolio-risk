# Randomized Tensor-Train Surrogates for Portfolio Risk
 
**Fast VaR and Expected Shortfall for multi-asset option books using TT-cross and randomized TT rounding.**

This project will try to test if a randomized tensor-train surrogates is helpful for portfolio risk management. It will be based on the following references. I expect to spend two month to finish a demo (part time). 

## References
 
**Core**
 
1. *STN-GPR: A Singularity Tensor Network Framework for Efficient Option Pricing*, arXiv:2603.26318 (2026). TT-cross surrogates for portfolio revaluation in market risk (VaR/ES). The blueprint for this project.
2. H. Al Daas, G. Ballard, P. Cazeaux, E. Hallman, A. Międlar, M. Pasha, T. W. Reid, A. K. Saibaba, *Randomized algorithms for rounding in the tensor-train format*, SIAM J. Sci. Comput. 45 (2023), arXiv:2110.04393. The randomized rounding algorithms used in Phase 4.
3. R. Sakurai, H. Takahashi, K. Miyamoto, *Learning parameter dependence for Fourier-based option pricing with tensor trains*, arXiv:2405.00701. TT surrogates that keep market parameters as inputs.
 
**Further reading**
 
4. I. Oseledets, E. Tyrtyshnikov, *TT-cross approximation for multidimensional arrays*, Linear Algebra Appl. 432 (2010). The original TT-cross algorithm.
5. K. Glau, D. Kressner, F. Statti, *Low-rank tensor approximation for Chebyshev interpolation in parametric option pricing*, arXiv:1902.04367.
6. H. Al Daas, G. Ballard, L. Grigori, M. Martínez Aguilar, A. K. Saibaba, B. D. Verma, *Adaptive randomized tensor train rounding using Khatri–Rao products*, arXiv:2511.03598.
7. D. Kressner, B. Vandereycken, R. Voorhaar, *Streaming tensor train approximation*, arXiv:2208.02600.
8. C. Camaño, E. N. Epperly, J. A. Tropp, *Successive randomized compression: a randomized algorithm for the compressed MPO–MPS product*, Quantum 10 (2026), arXiv:2504.06475.

## Rough plan
 
1. Pull daily prices for a few liquid stocks/ETFs, a risk-free rate and VIX. Calibrate a simple multi-asset model.
2. Build a small book of basket/rainbow options with a slow Monte Carlo pricer as ground truth.
3. Build TT surrogates per instrument with TT-cross (e.g. using `teneva`).
4. Sum them into a portfolio TT. Compare deterministic and randomized TT rounding as the book grows.
5. Compute VaR/ES from the surrogate, compare with full revaluation, and backtest.
6. Note where it breaks, e.g. non-smooth payoffs and high dimension.
 
## Data (planned)
 
- Prices: `yfinance`
- Risk-free rate and VIX: FRED
- Optional historical options data, if available: WRDS / OptionMetrics
 
