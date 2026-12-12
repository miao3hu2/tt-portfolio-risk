"""
Two reference pricers for 5-asset basket puts, like the ones used in the STN-GPR paper.

Model (an assumption you choose, not something the pricer discovers):
  each stock follows geometric Brownian motion under the risk-neutral measure
      dS_i = r S_i dt + sigma_i S_i dW_i,   corr(dW_i, dW_j) = rho_ij
  The paper's exact volatilities / correlations are not reproduced here;
  SIGMA and RHO below are placeholders. Change them to suit your setting.

Pricer 1: European put on the GEOMETRIC average  -> exact closed-form formula (cheap)
Pricer 2: American put on the ARITHMETIC average -> Longstaff-Schwartz Monte Carlo (expensive)

Both have the same signature:  price(spots[5], K, r, T) -> float
That is all a "pricer" is: a function from the 8 inputs to a price.
"""
import numpy as np
from scipy.stats import norm

N_ASSETS = 5
SIGMA = np.array([0.20, 0.25, 0.30, 0.22, 0.28])   # placeholder volatilities
RHO = 0.3 * np.ones((N_ASSETS, N_ASSETS)) + 0.7 * np.eye(N_ASSETS)  # placeholder correlations
COV = RHO * np.outer(SIGMA, SIGMA)                   # covariance per unit time
CHOL = np.linalg.cholesky(RHO)


def european_geometric_basket_put(spots, K, r, T):
    """Exact price. The geometric average of lognormal stocks is lognormal,
    so a Black-Scholes-style formula applies."""
    spots = np.asarray(spots, dtype=float)
    n = len(spots)
    var_G = COV.sum() / n**2                          # variance rate of log G
    mean_logG = np.log(spots).mean() + (r - 0.5 * (SIGMA**2).mean()) * T
    F = np.exp(mean_logG + 0.5 * var_G * T)           # forward of G
    s = np.sqrt(var_G * T)
    d1 = (np.log(F / K) + 0.5 * s**2) / s
    d2 = d1 - s
    return np.exp(-r * T) * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def _simulate_paths(spots, r, T, n_paths, n_steps, rng):
    """Correlated GBM paths, shape (n_paths, n_steps+1, n_assets)."""
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps, N_ASSETS)) @ CHOL.T
    log_inc = (r - 0.5 * SIGMA**2) * dt + SIGMA * np.sqrt(dt) * Z
    log_paths = np.log(spots) + np.cumsum(log_inc, axis=1)
    log_paths = np.concatenate([np.broadcast_to(np.log(spots), (n_paths, 1, N_ASSETS)), log_paths], axis=1)
    return np.exp(log_paths)


def american_arithmetic_basket_put(spots, K, r, T, n_paths=10_000, n_steps=30, seed=0):
    """Longstaff-Schwartz Monte Carlo (paper: 10,000 paths, 30 time steps).
    At each exercise date, regress the discounted future cash flow on the basket
    average (polynomial basis) over in-the-money paths, and exercise where the
    immediate payoff beats the estimated continuation value."""
    rng = np.random.default_rng(seed)
    spots = np.asarray(spots, dtype=float)
    dt = T / n_steps
    disc = np.exp(-r * dt)
    A = _simulate_paths(spots, r, T, n_paths, n_steps, rng).mean(axis=2)  # basket average
    cash = np.maximum(K - A[:, -1], 0.0)              # payoff at maturity
    for t in range(n_steps - 1, 0, -1):
        cash *= disc
        exercise = np.maximum(K - A[:, t], 0.0)
        itm = exercise > 0
        if itm.sum() > 4:
            x = A[itm, t] / K                          # scale for a well-conditioned fit
            X = np.vstack([np.ones_like(x), x, x**2, x**3]).T
            coef, *_ = np.linalg.lstsq(X, cash[itm], rcond=None)
            cont = X @ coef
            ex_now = exercise[itm] > cont
            idx = np.where(itm)[0][ex_now]
            cash[idx] = exercise[idx]
    price = disc * cash.mean()
    return max(price, max(K - spots.mean(), 0.0))     # can always exercise today


def american_arithmetic_basket_put_ql(spots, K, r, T, n_paths=10_000, n_steps=30, seed=0):
    """Same signature as american_arithmetic_basket_put, priced with QuantLib's
    MCAmericanBasketEngine. Prices differ by a few percent (QuantLib fits the exercise
    rule on separate paths, a low-biased estimate; the version above is high-biased).
    T is rounded to whole days."""
    import QuantLib as ql
    today = ql.Settings.instance().evaluationDate
    dc = ql.Actual365Fixed()
    maturity = today + int(round(T * 365))            # QuantLib needs a date
    rate = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    div = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    procs = [ql.BlackScholesMertonProcess(
                 ql.QuoteHandle(ql.SimpleQuote(float(s))), div, rate,
                 ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), float(v), dc)))
             for s, v in zip(spots, SIGMA)]
    corr = ql.Matrix(N_ASSETS, N_ASSETS)
    for i in range(N_ASSETS):
        for j in range(N_ASSETS):
            corr[i][j] = float(RHO[i, j])
    payoff = ql.AverageBasketPayoff(ql.PlainVanillaPayoff(ql.Option.Put, K), N_ASSETS)
    option = ql.BasketOption(payoff, ql.AmericanExercise(today, maturity))
    option.setPricingEngine(ql.MCAmericanBasketEngine(
        ql.StochasticProcessArray(procs, corr), "pseudorandom",
        timeSteps=n_steps, requiredSamples=n_paths,
        seed=seed + 1,                    # QuantLib treats seed=0 as "random"
        nCalibrationSamples=20_000,       # its default 2048 prices too low for 5 assets
        polynomOrder=2))
    return option.NPV()


if __name__ == "__main__":
    spots = [100, 90, 110, 95, 105]
    K, r, T = 100.0, 0.03, 1.0

    # Check 1: closed form vs plain Monte Carlo for the European geometric put
    rng = np.random.default_rng(1)
    ST = _simulate_paths(np.array(spots, float), r, T, 200_000, 1, rng)[:, -1, :]
    G = np.exp(np.log(ST).mean(axis=1))
    mc = np.exp(-r * T) * np.maximum(K - G, 0).mean()
    print(f"European geometric put  closed form: {european_geometric_basket_put(spots, K, r, T):.4f}")
    print(f"European geometric put  Monte Carlo: {mc:.4f}")

    # Check 2: American >= European for the arithmetic put
    A = ST.mean(axis=1)
    euro_arith = np.exp(-r * T) * np.maximum(K - A, 0).mean()
    print(f"European arithmetic put Monte Carlo: {euro_arith:.4f}")
    print(f"American arithmetic put LSMC       : {american_arithmetic_basket_put(spots, K, r, T):.4f}")
    print(f"American arithmetic put QuantLib   : {american_arithmetic_basket_put_ql(spots, K, r, T):.4f}")
