from itertools import permutations

import scipy.sparse as sps

import jax
import jax.numpy as jnp


@jax.jit
def svec(A):
    """
    symmetric vectorize
    """
    dim = A.shape[0]
    M = A.at[jnp.triu_indices(dim, k=1)].multiply(2. ** 0.5)

    return M[jnp.triu_indices(dim, k=0)]


def symbasis(n):
    """
    The orthogonal basis matrix of Sn, the size-n symmetric matrices Sn
    """
    ndof = n * (n + 1) // 2

    # Enumerate the subscripts of a lower triangular matrix
    jj, ii = jnp.triu_indices(n)

    # Convert the subscripts into indices
    ii1 = ii + jj * n
    ii2 = ii * n + jj

    # Number according to DOFs
    jj = jnp.arange(ndof)

    # Scaling to make the matrix unitary
    kk = jnp.sqrt(0.5) * jnp.ones((ndof, 2))
    kk = kk.at[ii1 == ii2].set(0.5)

    ii = jnp.hstack([ii1, ii2])
    jj = jnp.hstack([jj, jj])

    V = jnp.zeros((n ** 2, ndof))

    return V.at[ii, jj].add(kk.flatten('F'))


def spsymbasis(n):
    """
    Sparse version of symbasis()
    """
    ndof = n * (n + 1) // 2

    # Enumerate the subscripts of a lower triangular matrix
    jj, ii = jnp.triu_indices(n)

    # Convert the subscripts into indices
    ii1 = ii + jj * n
    ii2 = ii * n + jj

    # Number according to DOFs
    jj = jnp.arange(ndof)

    # Scaling to make the matrix unitary
    kk = jnp.sqrt(0.5) * jnp.ones((ndof, 2))
    kk = kk.at[ii1 == ii2].set(0.5)

    ii = jnp.hstack([ii1, ii2])
    jj = jnp.hstack([jj, jj])

    V = sps.coo_matrix((kk.flatten('F'), (ii, jj)), shape=(n ** 2., ndof))

    return V.todense()


def spcomms(m, n):
    row = jnp.arange(m * n)
    col = row.reshape((m, n), order='F').ravel()
    data = jnp.ones(m * n, dtype=jnp.int8)
    K = sps.csr_array((data, (row, col)), shape=(m * n, m * n))

    return K


def comms_invperm(m, n):
    """
    Returns the inverse permutation slot of commutation matrix K(m, n)
    """
    inv_perm = jnp.arange(m * n).reshape((n, m), order='F').ravel()

    return inv_perm


def orthogonal_hess(r):
    I = jnp.eye(r)
    sqrt2 = 2 ** 0.5

    row_idx = []
    col_idx = []
    svec_factor = []
    for i in range(r):
        for j in range(i, r):
            row_idx.append(i)
            col_idx.append(j)

            if i == j:
                svec_factor.append(1)
            else:
                svec_factor.append(sqrt2)

    EE = jnp.einsum('ij, ik->ijk', I[row_idx, :], I[:, col_idx].T)
    EE *= jnp.array(svec_factor)[:, None, None]

    return jnp.kron(EE, I) + jnp.kron(EE.transpose(0, 2, 1), I)


def coo_perm_col(A, perm):
    """
    Permute the columns of a sparse COO array
    """
    A_perm = sps.coo_matrix((A.data, (A.row, perm[A.col])), shape=A.shape)

    return A_perm


def coo_perm_both(A, perm):
    """
    Permute the rows and columns of a sparse COO array
    """
    A_perm = sps.coo_matrix(
        (A.data, (perm[A.row], perm[A.col])), shape=A.shape)

    return A_perm


def error_rate_perm(unique_label, pred_label, true_label):
    n = true_label.size
    label_perm = []
    err_rate = []
    for p in permutations(unique_label.tolist()):
        p = jnp.array(p)
        label_perm.append(p)
        err_rate.append((jnp.array(p)[pred_label] != true_label).sum() / n)

    err_rate = jnp.array(err_rate)
    min_id = err_rate.argmin()

    return (err_rate[min_id].item(), label_perm[min_id])
