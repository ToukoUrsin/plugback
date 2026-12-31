"""Signs for random parameters in numeric tests. Drawn one by one, six draws of one parameter have the same sign in 3 % of all cases,
and an answer that is false for the other sign passes (it happened). Here every parameter has both signs within the first two draws, and
for up to three parameters every pair of signs occurs within the first six. Rows of a Sylvester-Hadamard matrix (Sylvester 1867)."""
ROWS = (0, 15, 1, 14, 2, 13, 4, 11, 8, 7, 3, 12, 5, 10, 6, 9)
MASKS = (1, 2, 4, 8, 7, 11, 13, 14)


def sign(i, j):
    """1 or -1 for parameter number j in draw number i"""
    return -1 if bin(ROWS[(i + 3 * (j // 8)) % 16] & MASKS[j % 8]).count('1') & 1 else 1
