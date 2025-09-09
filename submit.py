import numpy as np
from sklearn.svm import LinearSVC
from scipy.linalg import khatri_rao

################################
# Non Editable Region Starting #
################################
def my_fit(X_train, y_train):
################################
#  Non Editable Region Ending  #
################################

    # Convert challenges to d_i = 1 - 2*c_i
    d = 1 - 2 * X_train

    # Compute intermediate features (linear terms + suffix products)
    intermediate = []
    for sample in d:
        suffix = []
        current_product = 1    
        for i in reversed(range(8)):
            current_product *= sample[i]
            suffix.append(current_product)

        # Combine linear terms (d0-d7) and
        # suffix products (d7*d6, d7*d6*d5, ..., d7*d6*...*d0)
        features = np.concatenate([sample, suffix[1:]])
        intermediate.append(features)

    # Compute pairwise products (upper triangle)
    pairwise_features = []
    for vec in intermediate:
        outer = np.outer(vec, vec)
        triu_indices = np.triu_indices_from(outer, k=1)
        pairwise = outer[triu_indices]
        pairwise_features.append(pairwise)
    X_mapped = np.array(pairwise_features)

    # apply LinearSVC 
    model = LinearSVC(C=1.0, loss='hinge', tol=1e-3, dual=True)
    model.fit(X_mapped, y_train)
    W = model.coef_.flatten()
    b = model.intercept_[0]
    return W, b

################################
# Non Editable Region Starting #
################################
def my_map(X):
################################
#  Non Editable Region Ending  #
################################

    # Convert challenges to d_i = 1 - 2*c_i
    d = 1 - 2 * X

    # Compute intermediate features (linear terms + suffix products)
    intermediate = []
    for sample in d:
        suffix = []
        current_product = 1
        for i in reversed(range(8)):
            current_product *= sample[i]
            suffix.append(current_product)

        # Combine linear terms (d0-d7) and 
        # suffix products (d7*d6, d7*d6*d5, ..., d7*d6*...*d0)
        features = np.concatenate([sample, suffix[1:]])
        intermediate.append(features)

    # Compute pairwise products (upper triangle)
    pairwise_features = []
    for vec in intermediate:
        outer = np.outer(vec, vec)
        triu_indices = np.triu_indices_from(outer, k=1)
        pairwise = outer[triu_indices]
        pairwise_features.append(pairwise)

    feat = np.array(pairwise_features)
    return feat

################################
# Non Editable Region Starting #
################################
def my_decode(w):
################################
#  Non Editable Region Ending  #
################################

    # w is a 65-dim vector: 64 weights + 1 bias at the end
    weights = w[:-1]
    bias = w[-1]
    
    alpha = np.zeros(64)
    alpha[0] = weights[0]
    alpha[1:] = weights[1:]
    beta = np.zeros(64)
    beta[-1] = bias     # Only last beta is nonzero

    # Compute delays using alpha and beta
    a = alpha + beta
    b_i = alpha - beta

    p = np.maximum(a, 0)
    q = np.maximum(-a, 0)
    r = np.maximum(b_i, 0)
    s = np.maximum(-b_i, 0)
    return p, q, r, s
