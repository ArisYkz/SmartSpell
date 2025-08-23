"""
edit_distance.py
Implements edit distance algorithms for spelling correction.
"""

from typing import List


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Compute Levenshtein distance between two words.
    Allows insertions, deletions, substitutions.
    """
    len1, len2 = len(s1), len(s2)

    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]

    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j

    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )

    return dp[len1][len2]


def damerau_levenshtein_distance(s1: str, s2: str) -> int:
    """
    Compute full Damerau-Levenshtein distance using Optimal String Alignment algorithm.
    Handles insertions, deletions, substitutions, and transpositions.
    """
    len1, len2 = len(s1), len(s2)
    maxdist = len1 + len2
    da = {}

    # Matrix with padding
    dp = [[0] * (len2 + 2) for _ in range(len1 + 2)]
    dp[0][0] = maxdist
    for i in range(len1 + 1):
        dp[i + 1][0] = maxdist
        dp[i + 1][1] = i
    for j in range(len2 + 1):
        dp[0][j + 1] = maxdist
        dp[1][j + 1] = j

    for i in range(1, len1 + 1):
        db = 0
        for j in range(1, len2 + 1):
            i1 = da.get(s2[j - 1], 0)
            j1 = db
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            if cost == 0:
                db = j

            dp[i + 1][j + 1] = min(
                dp[i][j] + cost,                  # substitution
                dp[i + 1][j] + 1,                 # insertion
                dp[i][j + 1] + 1,                 # deletion
                dp[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1)  # transposition
            )
        da[s1[i - 1]] = i

    return dp[len1 + 1][len2 + 1]


def min_edit_distance(s1: str, s2: str, method: str = "levenshtein") -> int:
    """
    Compute minimum edit distance between two words.
    :param s1: first word
    :param s2: second word
    :param method: "levenshtein" or "damerau"
    :return: edit distance
    """
    if method == "levenshtein":
        return levenshtein_distance(s1, s2)
    elif method == "damerau":
        return damerau_levenshtein_distance(s1, s2)
    else:
        raise ValueError("Invalid method. Choose 'levenshtein' or 'damerau'.")


if __name__ == "__main__":
    # Small tests
    print("levenshtein('kitten','sitting') =", min_edit_distance("kitten", "sitting"))
    print("damerau('ca','abc') =", min_edit_distance("ca", "abc", method="damerau"))  # should be 2
