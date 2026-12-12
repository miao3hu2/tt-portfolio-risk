"""
TT-cross surrogate skeleton. The pricer is a black box: pricer(spots, K, r, T) -> price.
Swapping pricers (yours, QuantLib, ...) means passing a different function; nothing here changes.
"""
from dataclasses import dataclass

import numpy as np


# ---- 1. The inputs, defined once: name and range. Order = order of tensor modes.
@dataclass(frozen=True)
class Input:
    name: str
    low: float
    high: float


INPUTS = [Input(f"S{i + 1}", 50.0, 150.0) for i in range(5)] + [
    Input("K", 80.0, 120.0),
    Input("r", 0.0, 0.06),
    Input("T", 0.1, 2.0),
]


def call_pricer(pricer, x):
    """The only place that knows how an input vector maps onto the pricer's arguments."""
    return pricer(x[:5], x[5], x[6], x[7])


# ---- 2. Grid: Chebyshev nodes per input (smooth prices -> fast convergence)
def chebyshev_nodes(inp: Input, n: int) -> np.ndarray:
    k = np.arange(n)
    return 0.5 * (inp.low + inp.high) + 0.5 * (inp.high - inp.low) * np.cos(np.pi * (2 * k + 1) / (2 * n))


def lagrange_basis(x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Values of the n Lagrange polynomials at points x, shape (len(x), n). Barycentric form."""
    n = nodes.size
    w = (-1.0) ** np.arange(n) * np.sin(np.pi * (2 * np.arange(n) + 1) / (2 * n))
    d = x[:, None] - nodes[None, :]
    exact = np.isclose(d, 0.0, atol=1e-14)
    d[exact] = 1.0
    L = w / d
    L /= L.sum(axis=1, keepdims=True)
    hit = exact.any(axis=1)
    L[hit] = exact[hit].astype(float)
    return L


# ---- 3. The tensor the cross algorithm samples: index tuple -> price (cached: pricer is slow)
def tensor_function(pricer, grids):
    cache = {}

    def f(idx):                                   # idx: (batch, d) integer array
        out = np.empty(len(idx))
        for b, row in enumerate(np.asarray(idx, dtype=int)):
            key = tuple(row)
            if key not in cache:
                cache[key] = call_pricer(pricer, np.array([g[i] for g, i in zip(grids, row)]))
            out[b] = cache[key]
        return out

    f.cache = cache
    return f


def tt_cross(f, shape, max_rank):
    """Return TT cores [G_k of shape (r_{k-1}, n_k, r_k)] approximating the tensor f(idx).
    TODO: plug in teneva (teneva.cross) or your own implementation (Oseledets-Tyrtyshnikov 2010)."""
    raise NotImplementedError


# ---- 4. The surrogate: cores + grids, evaluated anywhere in the box by interpolation
@dataclass
class Surrogate:
    cores: list
    grids: list

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """X: (batch, d) input points -> (batch,) approximate prices."""
        v = np.ones((X.shape[0], 1))
        for k, (G, nodes) in enumerate(zip(self.cores, self.grids)):
            L = lagrange_basis(X[:, k], nodes)                   # (batch, n_k)
            v = np.einsum("ba,bn,anc->bc", v, L, G)
        return v[:, 0]


def build_tt_surrogate(pricer, inputs=INPUTS, n_nodes=16, max_rank=10) -> Surrogate:
    grids = [chebyshev_nodes(inp, n_nodes) for inp in inputs]
    cores = tt_cross(tensor_function(pricer, grids), [n_nodes] * len(inputs), max_rank)
    return Surrogate(cores, grids)


# ---- 5. Accuracy check: uses the pricer only through call_pricer, works for any pricer
def accuracy_check(surrogate, pricer, inputs=INPUTS, n_points=200, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(i.low, i.high, n_points) for i in inputs])
    exact = np.array([call_pricer(pricer, x) for x in X])
    err = np.abs(surrogate(X) - exact)
    return {"max_abs": err.max(), "mean_abs": err.mean(), "rel_l2": np.linalg.norm(err) / np.linalg.norm(exact)}


if __name__ == "__main__":
    from basket_pricers import european_geometric_basket_put   # swap the pricer here only

    s = build_tt_surrogate(european_geometric_basket_put)
    print(accuracy_check(s, european_geometric_basket_put))
