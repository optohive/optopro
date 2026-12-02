"""Optional methods on Python ports of two MATLAB originals by von Lühmann et al.:
BLISSARD (https://github.com/avolu/BLISSARD; NeuroImage 200:72-88, 2019) and tCCA
(https://github.com/avolu/tCCA-GLM; NeuroImage 208:116472, 2020). Used through fNIRSPro
(o.blissard(), o.glm(tcca=True)), or directly:

    from optopro.extras import blissard_correct, tcca_regressors

And, experimental, two uses of a Monte Carlo simulation of the light in the head:
scalp regression weighted by it (o.scr(sensitivity=...)), and ground truth for testing
methods, a known activation carried to the channels and added to a real recording:

    from optopro.extras.sensitivity import head_sensitivity, sensitivity_regression
    from optopro.extras.ground_truth import inject_activation, recovery

And a third: where on the brain a response lies, as an image (o.dot(), o.plot_dot()):

    from optopro.extras.dot import dot_image, plot_dot
"""

from .methods import blissard_correct, tcca_regressors

__all__ = ["blissard_correct", "tcca_regressors"]
