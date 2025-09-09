import numpy as np
import sklearn
from scipy.linalg import khatri_rao
from sklearn.linear_model import LogisticRegression

# You are allowed to import any submodules of sklearn that learn linear models e.g. sklearn.svm etc
# You are not allowed to use other libraries such as keras, tensorflow etc
# You are not allowed to use any scipy routine other than khatri_rao

################################
# Non Editable Region Starting #
################################
def my_fit( X_train, y_train ):
################################
#  Non Editable Region Ending  #
################################
    """
    Learn a linear model to predict the ML-PUF responses.
    X_train: array of shape (n_samples, 8) with bits {0,1}
    y_train: array of shape (n_samples,) with bits {0,1}
    Returns:
      W: array of shape (D̃,) weights
      b: scalar bias (set to 0 since bias absorbed in feature map)
    """
    # Map training challenges to feature space
    Phi = my_map(X_train)
    # Use logistic regression without intercept (bias absorbed in constant feature)
    clf = LogisticRegression(fit_intercept=False, solver='lbfgs', max_iter=1000)
    clf.fit(Phi, y_train)
    W = clf.coef_.ravel()
    b = 0.0
    return W, b

################################
# Non Editable Region Starting #
################################
def my_map( X ):
################################
#  Non Editable Region Ending  #
################################
    """
    Feature map for ML-PUF: transforms each 8-bit challenge into an 81-dimensional vector
    implementing the quadratic (pairwise) feature map on the 9-dimensional augmented base features.
    X: array of shape (n_samples, 8) with bits {0,1}
    Returns:
      Phi: array of shape (n_samples, 81)
    """
    # Convert bits {0,1} to {-1,+1}
    X_pm1 = 2 * X - 1
    # Compute base arbiter-PUF features: cumulative product of flipped bit-signals
    base = np.cumprod(np.flip(X_pm1, axis=1), axis=1)
    base = np.flip(base, axis=1)
    # Prepend a constant 1 feature to absorb bias
    n_samples = X.shape[0]
    Phi0 = np.hstack([np.ones((n_samples,1)), base])  # shape (n,9)
    # Build pairwise (quadratic) features via Khatri-Rao product
    Phi = np.empty((n_samples, Phi0.shape[1]**2))
    for i in range(n_samples):
        vec = Phi0[i].reshape(-1,1)
        # Khatri-Rao of columns of vec with itself gives pairwise products
        Phi[i] = khatri_rao(vec, vec).ravel()
    return Phi

################################
# Non Editable Region Starting #
################################
def my_decode( w ):
################################
#  Non Editable Region Ending  #
################################
    """
    Recover non-negative delays (p,q,r,s) for a 64-bit arbiter PUF given its 65-dim linear model.
    w: array of shape (65,), where w[:-1] are the model weights and w[-1] is the bias b
    Returns:
      p, q, r, s: each array of shape (64,) with non-negative entries
    """
    # Extract weights and bias
    w_arr = w[:-1]
    b = w[-1]
    # Following additive-delay model inversion: alpha and beta
    alpha = w_arr.copy()
    beta = np.zeros_like(alpha)
    beta[-1] = b
    # Compute delays with minimal negative correction
    p = alpha + beta
    r = alpha - beta
    q = np.zeros_like(p)
    s = np.zeros_like(p)
    # Enforce non-negativity
    p = np.maximum(p, 0)
    r = np.maximum(r, 0)
    # Distribute any negative adjustment into q,s to preserve sums
    # (Here minimal: q and s remain zero)
    return p, q, r, s
