"""Classical regression algorithms (Pure Python 3.9+ stdlib only).

Includes:
- solve_linear_system: Gaussian elimination with partial pivoting
- GradientDescentLinearRegression1D: Batch GD 1D regression with per-step trajectory & monotonic loss
- RidgeRegression: Multi-feature linear & polynomial-quadratic Ridge regression via normal equations
"""
from __future__ import annotations

import math
from typing import Any, Sequence

try:
    from .metrics import StandardScaler, mse_score, r2_score
except ImportError:
    from metrics import StandardScaler, mse_score, r2_score


def solve_linear_system(A: Sequence[Sequence[float]], b: Sequence[float]) -> list[float]:
    """Solve dense linear system A x = b via Gaussian elimination with partial pivoting."""
    p = len(b)
    if p == 0 or len(A) != p:
        raise ValueError("Matrix A and vector b dimensions must match and be non-empty.")
    M = [[float(v) for v in row] for row in A]
    rhs = [float(v) for v in b]

    for col in range(p):
        pivot_row = max(range(col, p), key=lambda r: abs(M[r][col]))
        pivot_val = M[pivot_row][col]
        if abs(pivot_val) < 1e-12:
            raise ValueError(f"Singular or near-singular matrix encountered at pivot column {col}.")
        if pivot_row != col:
            M[col], M[pivot_row] = M[pivot_row], M[col]
            rhs[col], rhs[pivot_row] = rhs[pivot_row], rhs[col]

        inv_piv = 1.0 / M[col][col]
        row_c = M[col]
        for j in range(col, p):
            row_c[j] *= inv_piv
        rhs[col] *= inv_piv

        for r in range(p):
            if r == col:
                continue
            factor = M[r][col]
            if abs(factor) < 1e-15:
                continue
            row_r = M[r]
            for j in range(col, p):
                row_r[j] -= factor * row_c[j]
            rhs[r] -= factor * rhs[col]

    return rhs


class GradientDescentLinearRegression1D:
    """1D Linear Regression trained via batch Gradient Descent with full trajectory logging."""

    def __init__(self, learning_rate: float = 0.10, n_steps: int = 50) -> None:
        if not (0.0 < learning_rate < 0.5):
            raise ValueError("learning_rate must be in (0, 0.5) for guaranteed monotonic convergence on standardized x.")
        self.learning_rate = float(learning_rate)
        self.n_steps = int(n_steps)

        self.mean_x_: float = 0.0
        self.std_x_: float = 1.0
        self.w_z_: float = 0.0
        self.b_z_: float = 0.0
        self.slope_: float = 0.0
        self.intercept_: float = 0.0
        self.history_: list[dict[str, float]] = []
        self.mse_curve_: list[float] = []
        self.loss_curve_: list[float] = []

    def fit(self, x: Sequence[float], y: Sequence[float]) -> "GradientDescentLinearRegression1D":
        n = len(x)
        if n == 0 or len(y) != n:
            raise ValueError("x and y must be non-empty and equal length.")
        xf = [float(v) for v in x]
        yf = [float(v) for v in y]

        mean_x = sum(xf) / n
        var_x = sum((v - mean_x) ** 2 for v in xf) / n
        std_x = math.sqrt(var_x) if var_x > 1e-12 else 1.0
        z = [(v - mean_x) / std_x for v in xf]

        self.mean_x_ = mean_x
        self.std_x_ = std_x

        w_z = 0.0
        b_z = 0.0
        lr = self.learning_rate
        history: list[dict[str, float]] = []
        mse_curve: list[float] = []

        def record(step_idx: int, wz: float, bz: float) -> None:
            preds = [wz * zi + bz for zi in z]
            mse = mse_score(yf, preds)
            r2 = r2_score(yf, preds)
            slope_phys = wz / std_x
            intercept_phys = bz - slope_phys * mean_x
            mse_curve.append(mse)
            history.append(
                {
                    "step": step_idx,
                    "slope": round(slope_phys, 4),
                    "intercept": round(intercept_phys, 4),
                    "mse": round(mse, 2),
                    "rmse": round(math.sqrt(mse), 2),
                    "r2": round(r2, 4),
                }
            )

        record(0, w_z, b_z)
        inv_n = 1.0 / n
        for step in range(1, self.n_steps + 1):
            grad_w = 0.0
            grad_b = 0.0
            for zi, yi in zip(z, yf):
                err = (w_z * zi + b_z) - yi
                grad_w += err * zi
                grad_b += err
            w_z -= lr * (2.0 * inv_n * grad_w)
            b_z -= lr * (2.0 * inv_n * grad_b)
            record(step, w_z, b_z)

        self.w_z_ = w_z
        self.b_z_ = b_z
        self.slope_ = w_z / std_x
        self.intercept_ = b_z - self.slope_ * mean_x
        self.history_ = history
        self.mse_curve_ = [round(v, 4) for v in mse_curve]
        base_mse = mse_curve[0] if mse_curve[0] > 1e-12 else 1.0
        self.loss_curve_ = [round(v / base_mse, 6) for v in mse_curve]
        return self

    def predict(self, x: Sequence[float]) -> list[float]:
        return [self.slope_ * float(v) + self.intercept_ for v in x]


class RidgeRegression:
    """Multi-feature Linear & Quadratic-Feature Ridge Regression via closed-form normal equations."""

    def __init__(
        self,
        lam: float = 0.0,
        standardize: bool = True,
        poly_square_indices: Sequence[int] | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> None:
        self.lam = float(lam)
        self.standardize = bool(standardize)
        self.poly_square_indices = list(poly_square_indices) if poly_square_indices else []
        self.feature_names = list(feature_names) if feature_names is not None else None

        self.scaler_: StandardScaler | None = None
        self.coef_: list[float] = []
        self.intercept_: float = 0.0
        self.expanded_feature_names_: list[str] = []

    def _expand(self, X_scaled: list[list[float]]) -> list[list[float]]:
        if not self.poly_square_indices:
            return X_scaled
        out: list[list[float]] = []
        for row in X_scaled:
            extra = [row[idx] * row[idx] for idx in self.poly_square_indices]
            out.append(row + extra)
        return out

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "RidgeRegression":
        n = len(X)
        if n == 0 or len(y) != n:
            raise ValueError("X and y must be non-empty and equal length.")
        d_raw = len(X[0])
        base_names = self.feature_names if self.feature_names is not None else [f"f{j}" for j in range(d_raw)]
        self.expanded_feature_names_ = list(base_names) + [f"{base_names[idx]}^2" for idx in self.poly_square_indices]

        if self.standardize:
            self.scaler_ = StandardScaler().fit(X)
            X_base = self.scaler_.transform(X)
        else:
            self.scaler_ = None
            X_base = [[float(v) for v in row] for row in X]

        X_design = self._expand(X_base)
        d = len(X_design[0])
        p = d + 1  # last column is unpenalized intercept

        A = [[0.0] * p for _ in range(p)]
        rhs = [0.0] * p
        for row, yi in zip(X_design, y):
            yv = float(yi)
            xr = row + [1.0]
            for i in range(p):
                xri = xr[i]
                rhs[i] += xri * yv
                Ai = A[i]
                for j in range(i, p):
                    Ai[j] += xri * xr[j]
        for i in range(p):
            for j in range(i):
                A[i][j] = A[j][i]

        # Regularize feature weights only (never the intercept)
        reg = max(self.lam, 1e-10)
        for i in range(d):
            A[i][i] += reg

        theta = solve_linear_system(A, rhs)
        self.coef_ = theta[:-1]
        self.intercept_ = theta[-1]
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        if self.standardize and self.scaler_ is not None:
            X_base = self.scaler_.transform(X)
        else:
            X_base = [[float(v) for v in row] for row in X]
        X_design = self._expand(X_base)
        coef = self.coef_
        b = self.intercept_
        return [sum(wi * xi for wi, xi in zip(coef, row)) + b for row in X_design]

    def physical_slope_at_mean(self, feature_index: int) -> float:
        """Return partial derivative d(y)/d(x_j) evaluated at training mean (in physical units)."""
        if self.standardize and self.scaler_ is not None:
            return self.coef_[feature_index] / self.scaler_.stds_[feature_index]
        return self.coef_[feature_index]

    def weight_summary(self) -> dict[str, float]:
        out = {name: round(w, 4) for name, w in zip(self.expanded_feature_names_, self.coef_)}
        out["intercept"] = round(self.intercept_, 4)
        return out
