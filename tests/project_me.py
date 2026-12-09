"""Dev-module, since the projection functions not tested yet"""

# author: Thomas Haslwanter
# date: 2026-12-09

# Import standard packages
import numpy as np
from skinematics import vector


def projection_vector(vec: np.ndarray, to_vec: np.ndarray) -> np.ndarray:
    """Projection of 'vec' onto 'to_vec'."""

    if np.ndim(vec) == 1:
        is_matrix = False
    else:
        is_matrix = True
        if np.ndim(to_vec) != 1:
            print("At least one vector must be 1D!")
            raise NotImplementedError

    to_vec = np.atleast_2d(to_vec)
    to_vec_n = vector.normalize(to_vec)

    if is_matrix:
        dot_prod = np.atleast_2d(vec @ to_vec_n.T)
    else:
        dot_prod = np.atleast_2d(vec @ to_vec_n.T).T

    projected = dot_prod * to_vec_n

    return projected


def projection_plane(vec: np.ndarray, n_plane: np.ndarray) -> np.ndarray:
    """Projection into the plane perpendicular to n through zero

    Parameters
    ----------
    vec : Vector to be projected
    n_plane : Vector perpendicular to plane (does not have to be normalized)

    Returns
    -------
    vec_projected : Vector projected into the plane
    """
    vec = np.array(vec)
    n_plane = vector.normalize(n_plane)
    vec_projected = vec - projection_vector(vec, n_plane)

    return vec_projected


if __name__ == "__main__":
    v1 = np.r_[1, 0, 0]
    v2 = np.r_[1, 1, 0]
    v3 = np.r_[1, 1, 1]

    data = np.vstack((v2, v3))
    data2 = np.vstack((v1, v1))
    data3 = np.array([[1, 0, 0], [1, 1, 0]])

    print("Projection onto vector")
    print(projection_vector(data3, v3))
    """

    print('Projection onto vector')
    print(projection_vector(v1, v2))
    print(projection_vector(v1, v3))

    print('Projection onto matrix')
    print(projection_vector(v1, data))


    print('2nd case')
    print('Projection onto vector')
    print(projection_vector(v2, v1))
    print(projection_vector(v3, v1))

    print('Projection onto matrix')
    print(projection_vector(data, v1))

    print('Projection matrix onto matrix')
    print(projection_vector(data, data2))

    print(projection_plane(v2, v1))
    print(projection_plane(v3, v1))

    print(projection_plane(data, v1))
"""
