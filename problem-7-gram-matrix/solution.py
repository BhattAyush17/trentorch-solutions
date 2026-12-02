import numpy as np


def solve(X):
    # Return the Gram matrix X^T X.
    
  
     X = np.array(X)
     return np.dot(X.T, X)
