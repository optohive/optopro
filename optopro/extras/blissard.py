"""
Python port of BLISSARD.m by Alexander von Luehmann (2018/2019)
Original: https://github.com/avolu/BLISSARD  (MATLAB, commit 7b69f95, Jul 2019)
Method:   von Luehmann, Boukouvalas, Mueller, Adali (2019), NeuroImage 200:72-88,
          https://doi.org/10.1016/j.neuroimage.2019.06.021  -> please cite.

Algorithm (as in BLISSARD.m):
  1. z-score fNIRS X (time x channels) and accelerometer AC (time x axes)
  2. PCA of AC (and optionally of X)
  3. ERBM-ICA on X  ->  unmixing W, sources S = W X
  4. temporally embed the first `nc` accel PCs (NumOfEmb copies, lag tshift)
  5. CCA(S, embedded accel) -> source-side weights Wu, correlations ccac
  6. pattern matrix Au = cov(S) Wu cov(U)^-1; zero columns with ccac < ct
  7. artifact part of sources S_art = S^T Wu Au^T, high-pass 0.01 Hz
  8. S_clean = S - S_art;  X_clean = W^-1 S_clean;  undo PCA / z-score

Four points where the original deviates from what it presumably intends, or
does not work on our data. Each has a flag; the defaults use the corrected
behaviour:
  fix_pca_backprojection  With PCA on X (default in the original), the result
                          stays in PCA-score space; the rotation back to
                          channels is missing. Fixed here.
  faithful_embedding      Original uses circshift (wraps the end of the signal
                          to the start) and only overwrites 2*i samples, which
                          is correct only for tshift = 2. Fixed here: shift
                          with edge padding of i*tshift samples.
  fs                      Original hard-codes Fs = 0.5/0.06 (~8.33 Hz) for the
                          high-pass. Here your sampling rate is used.
  fit_on_highpass         Original estimates each source's artifact weights on
                          the full band (step 6), then high-passes the estimate
                          (step 7). The weights are then driven by slow drift a
                          source happens to share with the motion components,
                          and once the drift is filtered out, what remains is
                          their spikes, added to sources that had none. On our
                          test recording that doubled the spikes at the
                          accelerometer's jolts. Fixed here: the weights are
                          fitted on the high-passed sources and components, by
                          least squares on the kept components only.
"""

import numpy as np
import scipy as sp
from scipy.signal import butter, filtfilt
from tqdm import tqdm
import optopro._cedalion.sigdecomp.ICA_EBM as _ebm
import optopro._cedalion.sigdecomp.ERBM as _erbm
from optopro._cedalion.sigdecomp.ERBM import ERBM as ICA_ERBM


class _Linalg:
    """scipy.linalg, with toeplitz flattening its input as SciPy < 1.17 did."""

    def __getattr__(self, name):
        return getattr(sp.linalg, name)

    @staticmethod
    def toeplitz(c, r=None):
        return sp.linalg.toeplitz(np.ravel(c), None if r is None else np.ravel(r))


class _Scipy:
    linalg = _Linalg()

    def __getattr__(self, name):
        return getattr(sp, name)


_ica_progress = None  # a tqdm bar while blissard's ICA runs, advanced once per iteration


class _NumpyLinalg:
    """numpy.linalg, with eig on the (symmetric) covariances done by eigh.

    With `count`, det also advances _ica_progress: ICA_ERBM computes it exactly
    once per iteration, which makes it the ICA's progress signal.
    """

    def __init__(self, count: bool = False):
        self._count = count

    def __getattr__(self, name):
        return getattr(np.linalg, name)

    @staticmethod
    def eig(a):
        a = np.asarray(a)
        return np.linalg.eigh((a + a.T) / 2)

    def det(self, a):
        if self._count and _ica_progress is not None:
            _ica_progress.update(1)
        return np.linalg.det(a)


class _Random:
    """numpy.random, with rand for the ICA's random starts drawn normally, as MATLAB's
    randn. The per-sample weights, rand(1, T), stay uniform, as in MATLAB."""

    def __getattr__(self, name):
        return getattr(np.random, name)

    @staticmethod
    def rand(*shape):
        if len(shape) == 2 and shape[0] == 1 and shape[1] > 1:
            return np.random.rand(*shape)
        return np.random.randn(*shape)


class _Numpy:
    def __init__(self, count: bool = False):
        self.linalg = _NumpyLinalg(count)
        self.random = _Random()

    def __getattr__(self, name):
        return getattr(np, name)


# Three deviations in cedalion's ICA (cedalion.sigdecomp.ERBM and ICA_EBM) from Li &
# Adali's ERBM.m and ICA_EBM.m, fixed for its modules only. Remove once cedalion fixes
# them itself.
# - ICA_ERBM passes (n, 1) columns to scipy.linalg.toeplitz. SciPy >= 1.17 reads those
#   as a batch of 1x1 matrices instead of flattening them, and the ICA fails.
# - ICA_EBM and ICA_ERBM take eigenvectors of covariance matrices with np.linalg.eig,
#   which does not know they are symmetric: rounding makes the results complex, the
#   unmixing matrix comes out complex, and ICA_ERBM then misses sources (on three
#   known mixed sources it recovered one at r = 0.36; with eigh, all three at 1.0).
#   MATLAB's eig switches to the symmetric solver by itself.
# - The random starts (ICA_EBM's initial W, lfc's initial filter, the direction h) are
#   drawn uniformly on [0, 1) with rand, where the originals use randn. A start with
#   only positive entries is less varied; on test sources the effect was below 0.001
#   in the recovered sources' correlation, but _Random draws them as the originals do.
_erbm.sp = _Scipy()
_erbm.np = _Numpy(count=True)  # ICA_ERBM, the ICA itself: counted for the progress bar
_ebm.np = _Numpy()  # ICA_EBM, its starting guess


def _zscore(x):
    mu, sd = x.mean(0), x.std(0, ddof=1)
    return (x - mu) / sd, mu, sd


def _pca(x):
    """MATLAB-like pca: returns (coeff, score, mean). Signs may differ."""
    mu = x.mean(0)
    _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
    coeff = vt.T
    return coeff, (x - mu) @ coeff, mu


def canoncorr(X, Y):
    """Port of MATLAB canoncorr (assumes full-rank inputs)."""
    n = X.shape[0]
    X0, Y0 = X - X.mean(0), Y - Y.mean(0)
    Q1, R1 = np.linalg.qr(X0)
    Q2, R2 = np.linalg.qr(Y0)
    L, D, Mt = np.linalg.svd(Q1.T @ Q2, full_matrices=False)
    A = np.linalg.solve(R1, L) * np.sqrt(n - 1)
    B = np.linalg.solve(R2, Mt.T) * np.sqrt(n - 1)
    r = np.clip(D, 0.0, 1.0)
    return A, B, r, X0 @ A, Y0 @ B


def _embed(acc, tshift, n_emb, faithful):
    parts = [acc]
    T = acc.shape[0]
    for i in range(1, n_emb + 1):
        if faithful:  # exactly as BLISSARD.m
            a = np.roll(acc, i * tshift, axis=0)
            k = min(2 * i, T - 1)
            a[:k] = a[k]
        else:  # intended: delay with edge padding
            k = min(i * tshift, T - 1)
            a = np.vstack([np.repeat(acc[:1], k, axis=0), acc[: T - k]])
        parts.append(a)
    return np.hstack(parts)


def blissard(
    X,
    AC,
    fs,
    p=15,
    tshift=2,
    n_emb=None,
    nc=3,
    ct=0.4,
    normalize=True,
    pca_flags=(True, True),
    fix_pca_backprojection=True,
    faithful_embedding=False,
    faithful_fs=False,
    fit_on_highpass=True,
    progress=True,
):
    """
    X  : (time x channels) fNIRS data; the paper used raw intensities
    AC : (time x axes) accelerometer (optionally + gyroscope) on the same time base
    fs : sampling rate in Hz
    n_emb : number of embedded copies; default = max lag of ~1 s
    progress : show the ICA's iterations, the slow part, as a progress bar. It has
        no fixed end: the ICA stops when it converges (at most 500 + 200).
    Returns X_clean (time x channels) and a dict with intermediate results.
    """
    if n_emb is None:
        n_emb = max(1, int(round(1.0 * fs / tshift)))

    # 1) normalization
    if normalize:
        acc_n, _, _ = _zscore(AC)
        X1, mu_x, sd_x = _zscore(X)
    else:
        acc_n, X1 = AC, X

    # 2) PCA
    acc_pca = _pca(acc_n)[1] if pca_flags[0] else acc_n
    if pca_flags[1]:
        coeff_x, X_in, mu_pc = _pca(X1)
    else:
        X_in = X1

    # 3) ERBM ICA
    global _ica_progress
    _ica_progress = tqdm(
        desc=f"BLISSARD: ICA on {X_in.shape[1]} components",
        unit=" iterations",
        disable=not progress,
    )
    try:
        W = ICA_ERBM(X_in.T, p)
    finally:
        _ica_progress.close()
        _ica_progress = None
    S = W @ X_in.T  # sources x time

    # 4) temporal embedding of the first nc accelerometer PCs
    nc = min(nc, acc_pca.shape[1])
    acc_emb = _embed(acc_pca[:, :nc], tshift, n_emb, faithful_embedding)
    T = min(acc_emb.shape[0], S.shape[1])
    acc_emb, S = acc_emb[:T], S[:, :T]

    # 5) CCA between sources and embedded accelerometer
    Wu, Wv, ccac, U, V = canoncorr(S.T, acc_emb)

    fs_hp = 0.5 / 0.06 if faithful_fs else fs
    d, c = butter(3, 0.01 / (fs_hp / 2), btype="high")
    pad = 3 * (max(len(d), len(c)) - 1)  # MATLAB's filtfilt padding (SciPy's is 3 longer)
    keep = ccac >= ct

    if fit_on_highpass:
        # 6+7) regress each high-passed source on the high-passed kept components
        S_h = filtfilt(d, c, S.T, axis=0, padlen=pad)  # time x sources
        U_h = filtfilt(d, c, U[:, keep], axis=0, padlen=pad)
        S_art_f = U_h @ np.linalg.lstsq(U_h, S_h, rcond=None)[0]
    else:
        # 6) pattern matrix, keep only components with correlation >= ct
        Au = np.cov(S) @ Wu @ np.linalg.inv(np.cov(U, rowvar=False))
        Au[:, ~keep] = 0.0

        # 7) artifactual part of the sources, high-pass filtered
        S_art = S.T @ Wu @ Au.T  # time x sources
        S_art_f = filtfilt(d, c, S_art, axis=0, padlen=pad)

    # 8) clean and back-project
    S_c = S - S_art_f.T
    X_cnn = (np.linalg.inv(W) @ S_c).T  # time x comps
    if pca_flags[1] and fix_pca_backprojection:
        X_cnn = X_cnn @ coeff_x.T + mu_pc  # back to channels
    X_c = X_cnn * sd_x + mu_x if normalize else X_cnn

    info = dict(
        W=W,
        S=S,
        S_art=S_art_f,
        ccac=ccac,
        U=U,
        V=V,
        acc_emb=acc_emb,
        n_removed=int((ccac >= ct).sum()),
    )
    return X_c, info
