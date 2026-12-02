"""
Python port of rtcca.m and cshrink.m by Alexander von Luehmann, and of the regressor
construction in run_CCA.m, from the tCCA-GLM repository
Original: https://github.com/avolu/tCCA-GLM  (MATLAB, folder tCCA/)
Method:   von Luehmann, Li, Mueller, Boas, Yuecel (2020), NeuroImage 208:116472,
          https://doi.org/10.1016/j.neuroimage.2019.116472  -> please cite.
cshrink.m is itself a reduced form of CLSUTIL_SHRINKAGE from the BBCI toolbox
(Blankertz et al. 2016), after Ledoit & Wolf (2004) and Schaefer & Strimmer (2005).

Algorithm (as in rtcca.m, then run_CCA.m):
  1. auxiliary signals AUX (accelerometer, physiology), low-passed 0-0.5 Hz, with the
     short-separation channels appended, z-scored               (run_CCA.m)
  2. temporally embed AUX: NumOfEmb copies, each shifted by i * tau samples
  3. z-score the fNIRS signals X and the embedded AUX (Y)
  4. covariance matrices Cxx, Cyy, shrunk towards a scaled identity with the
     'optimal' Ledoit-Wolf parameter (cshrink); cross-covariance Cxy empirical
  5. CCA as the generalised eigenvalue problem
         [0 Cxy; Cyx 0] v = rho [Cxx 0; 0 Cyy] v,
     keeping the min(rank X, rank Y) largest eigenvalues rho (the canonical
     correlations); v splits into the filters Wx (for X) and Wy (for Y)
  6. regressors for new data: its embedded, z-scored AUX times the Wy columns whose
     canonical correlation exceeds the threshold ct (0.3 in run_CCA.m)

Points where the port deviates from the original. Each has a flag or is noted;
the defaults use the corrected behaviour where the original presumably intends it:
  faithful_embedding  The original shifts with circshift (wrapping the end of the
                      signal to its start) and overwrites only the first 2*i rows,
                      which is exact only for tau = 2, the value run_CCA.m uses.
                      Fixed here: shift with edge padding of i*tau samples. For
                      tau = 2 both give the same result.
  cshrink clipping    The original references an undefined `opt.Verbose` when the
                      shrinkage parameter falls outside [0, 1], which would stop
                      with an error; here it is clipped silently, as intended.
  unused canoncorr    rtcca.m also calls MATLAB's canoncorr on unscaled data, but
                      never uses its results; it is left out.
  pca flags           flags.pcaf is kept (default off, as in run_CCA.m).
  split embedding     `rtcca_embedded` takes an already embedded AUX, so the
                      embedding can be done on a whole recording before training
                      rows are selected (training on non-contiguous stretches would
                      otherwise shift samples across the gaps between them).
"""

import numpy as np
import scipy.linalg


def _zscore(x):
    """MATLAB-like zscore: columns centred and scaled by the sample SD (ddof=1)."""
    return (x - x.mean(0)) / x.std(0, ddof=1)


def _pca(x):
    """MATLAB-like pca scores (centred data projected on its principal axes)."""
    xc = x - x.mean(0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt.T


def cshrink(X):
    """Covariance of X (features x samples) shrunk towards a scaled identity.

    Returns (Cstar, gamma, T): the shrunk covariance, the 'optimal' shrinkage
    parameter (Ledoit & Wolf 2004; Schaefer & Strimmer 2005) and the target.
    """
    p, n = X.shape
    Xn = X - X.mean(1, keepdims=True)
    S = Xn @ Xn.T
    Xn2 = Xn**2

    # target: diagonal matrix with the mean variance (common variance)
    nu = np.mean(np.diag(S))
    T = nu * np.eye(p)

    # optimal gamma for this target
    V = 1 / (n - 1) * (Xn2 @ Xn2.T - S**2 / n)
    gamma = n * V.sum() / ((S - T) ** 2).sum()
    gamma = float(np.clip(gamma, 0, 1))

    Cstar = (gamma * T + (1 - gamma) * S) / (n - 1)
    return Cstar, gamma, T


def embed(aux, tau, n_emb, faithful=False):
    """aux (time x signals) and NumOfEmb copies of it, copy i delayed by i * tau samples.

    The first samples of each delayed copy, which have no past to take, repeat the
    signal's first sample.
    """
    parts = [aux]
    T = aux.shape[0]
    for i in range(1, n_emb + 1):
        if faithful:  # exactly as rtcca.m
            a = np.roll(aux, i * tau, axis=0)
            k = min(2 * i, T - 1)
            a[:k] = a[k]
        else:  # delay with edge padding
            k = min(i * tau, T - 1)
            a = np.vstack([np.repeat(aux[:1], k, axis=0), aux[: T - k]])
        parts.append(a)
    return np.hstack(parts)


def rtcca_embedded(X, aux_emb, shrink=True):
    """Steps 3-5 of rtcca.m on an already embedded AUX.

    X: (time x channels) fNIRS data; aux_emb: (time x features) embedded AUX, the
    same samples. Returns a dict with the canonical correlations `ccac` (largest
    first), the filters `Au` (for X) and `Av` (for the embedded AUX), the sources
    `U` and `V`, and the shrinkage parameters `gammaX` and `gammaAUX`.
    """
    X = _zscore(X)
    Y = _zscore(aux_emb)
    T = X.shape[0]

    if shrink:
        Cxx, gamma_x, _ = cshrink(X.T)
        Cyy, gamma_y, _ = cshrink(Y.T)
    else:
        Cxx, gamma_x = X.T @ X / (T - 1), None
        Cyy, gamma_y = Y.T @ Y / (T - 1), None
    Cxy = X.T @ Y / (T - 1)

    dx, dy = Cxy.shape
    A = np.block([[np.zeros((dx, dx)), Cxy], [Cxy.T, np.zeros((dy, dy))]])
    B = np.block([[Cxx, np.zeros((dx, dy))], [np.zeros((dy, dx)), Cyy]])

    # A symmetric, B symmetric positive definite: a symmetric-definite problem,
    # like MATLAB's eigs(A, B, nev, 'largestreal')
    nev = min(np.linalg.matrix_rank(X), np.linalg.matrix_rank(Y))
    n = dx + dy
    rho, V = scipy.linalg.eigh(A, B, subset_by_index=[n - nev, n - 1])
    order = np.argsort(rho)[::-1]
    rho, V = rho[order], V[:, order]

    Wx, Wy = V[:dx], V[dx:]
    return dict(ccac=rho, Au=Wx, Av=Wy, U=X @ Wx, V=Y @ Wy, gammaX=gamma_x, gammaAUX=gamma_y)


def rtcca(
    X, AUX, tau, n_emb, ct=0.0, pca_flags=(False, False), shrink=True, faithful_embedding=False
):
    """rtcca.m: regressors from temporally embedded, shrinkage-regularised CCA.

    X: (time x channels) fNIRS data; AUX: (time x signals) auxiliary data.
    tau: embedding step in samples; n_emb: number of embedded copies.
    ct: return only components whose canonical correlation exceeds it.
    Returns (REG, ADD) as the original: the regressors on this data, and a dict of
    intermediate results including `Av_red`, the filters of the kept components.
    """
    aux = _pca(AUX) if pca_flags[0] else AUX
    x = _pca(X) if pca_flags[1] else X
    aux_emb = embed(aux, tau, n_emb, faithful_embedding)
    n = min(aux_emb.shape[0], x.shape[0])
    ADD = rtcca_embedded(x[:n], aux_emb[:n], shrink)
    keep = ADD["ccac"] > ct
    ADD["Av_red"] = ADD["Av"][:, keep]
    ADD["aux_emb"] = aux_emb
    return ADD["V"][:, keep], ADD


def test_regressors(AUX, Av_red, tau, n_emb, faithful_embedding=False):
    """run_CCA.m: regressors for new data from filters learnt on training data.

    AUX: (time x signals) auxiliary data of the new (test) recording, preprocessed
    like the training AUX; its embedding is z-scored and projected on Av_red.
    """
    return _zscore(embed(AUX, tau, n_emb, faithful_embedding)) @ Av_red
