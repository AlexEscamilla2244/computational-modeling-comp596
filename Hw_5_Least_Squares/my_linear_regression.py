import numpy as np
from scipy.linalg import inv

class MyLinearRegression:
    def __init__(self):
        # model parameters and stats
        self.coefs = None     # parameter vector beta
        self.cov = None       # covariance matrix of beta
        self.residuals = None # residuals (y - y_pred)
        self.sigma2 = None    # residual variance

    def fit(self, X, y):
        """
        Fit y = X·beta via ordinary least squares.

        X : array-like, shape (N,k)
        y : array-like, shape (N,)

        returns: beta (k,), covariance matrix (k,k)
        """
        # convert inputs to arrays
        X = np.array(X)
        y = np.array(y).flatten()
        # sizes
        N, k = X.shape

        # compute normal equations components
        XtX = X.T.dot(X)
        XtY = X.T.dot(y)

        # solve for beta
        self.coefs = inv(XtX).dot(XtY)

        # compute residuals
        y_pred = X.dot(self.coefs)
        self.residuals = y - y_pred

        # estimate variance of residuals
        self.sigma2 = (self.residuals.T.dot(self.residuals)) / (N - k)

        # covariance of beta
        self.cov = self.sigma2 * inv(XtX)

        return self.coefs, self.cov

    def predict(self, X_new):
        """Predict new values: y_pred = X_new·beta"""
        X_new = np.array(X_new)
        return X_new.dot(self.coefs)

    def errors(self):
        """Standard errors of fitted parameters"""
        return np.sqrt(np.diag(self.cov))
