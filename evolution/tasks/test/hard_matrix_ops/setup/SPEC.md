# matrix.py (matrices are lists of row lists)
- `shape(m)` -> `(rows, cols)`. A matrix must be non-empty with equal-length, non-empty rows, else ValueError (applies to every function below).
- `transpose(m)`, `multiply(a, b)` (ValueError when inner dimensions differ).
- `determinant(m)` for square matrices (ValueError otherwise); exact for integers.
- `inverse(m)` for square matrices, returning a matrix of `fractions.Fraction`; singular -> ValueError.
- Never mutate the inputs.
