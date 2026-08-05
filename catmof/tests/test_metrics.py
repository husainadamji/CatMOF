"""Unit tests for catmof.sbu_quantum_ml.training.metrics."""

import numpy as np
import pytest

from catmof.sbu_quantum_ml.training.metrics import evaluate_regression


def test_evaluate_regression_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    mae, r2, mape, rmse = evaluate_regression(y, y)
    assert mae == pytest.approx(0.0)
    assert r2 == pytest.approx(1.0)
    assert mape == pytest.approx(0.0)
    assert rmse == pytest.approx(0.0)


def test_evaluate_regression_known_values():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 2.0])
    mae, r2, mape, rmse = evaluate_regression(y_true, y_pred)
    # errors: 1, 0, 1 -> MAE 2/3, RMSE sqrt(2/3); SS_res=2, SS_tot=2 -> R2=0
    assert mae == pytest.approx(2 / 3)
    assert rmse == pytest.approx(np.sqrt(2 / 3))
    assert r2 == pytest.approx(0.0)
    assert mape == pytest.approx((1 / 1 + 0 / 2 + 1 / 3) / 3)


def test_evaluate_regression_flattens_2d_input():
    y_true = np.array([[1.0], [2.0], [3.0]])
    y_pred = np.array([[1.0], [2.0], [3.0]])
    mae, r2, mape, rmse = evaluate_regression(y_true, y_pred)
    assert (mae, rmse) == pytest.approx((0.0, 0.0))
