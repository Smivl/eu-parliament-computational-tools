# SVD ideal points (outside technique): places the MEPs on a 2D political map
import numpy as np


# MEP coordinates and the share of variance per dimension
def ideal_points(X, n_dims=2):
    Xd = X.toarray()

    # O is True where the MEP voted
    O = Xd != 0
    col_mean = Xd.sum(0) / np.maximum(O.sum(0), 1)
    Xc = np.where(O, Xd - col_mean, 0.0)      # centre each vote, missing stays 0

    # Xc = U S Vt
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

    # share of variance = squared singular values over their sum
    explained = S ** 2 / (S ** 2).sum()
    # divide by attendance, otherwise MEPs who missed votes are pulled to the centre
    coords = (Xc @ Vt[:n_dims].T) / O.mean(1, keepdims=True)
    return coords, explained


# flip signs so `left` is on the left of dim 1 (and `up` on top of dim 2)
def orient(coords, labels, left="GUE_NGL", up=None):
    c = coords.copy()

    # SVD signs are arbitrary, so flip an axis if the group is on the wrong side
    if c[labels == left, 0].mean() > 0:
        c[:, 0] *= -1
    if up is not None and c[labels == up, 1].mean() < 0:
        c[:, 1] *= -1
    return c
