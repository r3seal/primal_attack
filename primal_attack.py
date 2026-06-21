import numpy as np
from fpylll import IntegerMatrix, BKZ, LLL
from fpylll.algorithms.bkz2 import BKZReduction


def dual_embedding(A, b, q):
    """
    Kannan's Embedding:

        B =   [ qI_m   -A    b ]
              [ 0      I_n   0 ]
              [ 0      0     1 ]

    W bibliotece fpylll IntegerMatrix działa na wierszach ale nie kolumnach co powoduje błąd.
    Stąd macierz jest w transponowanej postaci.

        [ qI_m    0    0 ]
        [ -A^T   I_n   0 ]
        [ b^T     0    1 ]
    """
    m, n = A.shape
    d = m + n + 1

    B = IntegerMatrix(d, d)

    for i in range(m):
        B[i, i] = q

    for j in range(n):
        for i in range(m):
            B[m + j, i] = -int(A[i, j])

    for j in range(n):
        B[m + j, m + j] = 1

    for i in range(m):
        B[d - 1, i] = int(b[i])
    B[d - 1, d - 1] = 1

    return B


def bkz_reduce(B, block_size):
    """
    LLL + BKZ
    Zgodnie z heurystyką uSVP redukcja BKZ powinna ujawnić
    krótki wektor v_target = (e, s, 1).
    """
    d = B.nrows
    block_size = min(block_size, d)

    LLL.reduction(B)
    BKZReduction(B)(BKZ.Param(block_size=block_size))
    return B


def get_vectors(B):
    """Odczytuje wiersze zredukowanej bazy."""
    d = B.nrows
    return [np.array([B[i, j] for j in range(d)], dtype=np.int64) for i in range(d)]


def decode_vector(v, m, n):
    """
    v_target = (e, s, 1), więc trafienie ma ostatnią współrzędną +-1
    (BKZ może zwrócić -v).
    """
    last = v[-1]

    if abs(last) != 1:
        return None

    normalized = v * last

    e = normalized[:m]
    s = normalized[m:m + n]
    return e, s


def verify(A, s, e, b, q):
    """Sprawdza b = As + e (mod q)"""
    lhs = b % q
    rhs = (A @ s + e) % q
    return np.array_equal(lhs, rhs)


def primal_attack(A, b, q, block_size=40):
    """
    Embedding
    LLL + BKZ
    odczyt v_target z bazy
    weryfikacja względem b = As + e
    """
    m, n = A.shape

    B = dual_embedding(A, b, q)
    B = bkz_reduce(B, block_size)
    vecs = get_vectors(B)

    for v in vecs:
        decoded = decode_vector(v, m, n)
        if decoded is None:
            continue
        e, s = decoded
        if verify(A, s, e, b, q):
            return s

    return None
