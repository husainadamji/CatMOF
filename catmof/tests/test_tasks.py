"""Unit tests for catmof.sbu_quantum_ml.tasks."""

import pytest

from catmof.sbu_quantum_ml.tasks import get_task, BpnnTask


def test_get_task_known_key():
    task = get_task("oxo")
    assert isinstance(task, BpnnTask)
    assert task.target_column == "DEoxo (kcal/mol)"


def test_get_task_hat_key():
    assert get_task("hat").name == "hat"


def test_get_task_unknown_key_raises():
    with pytest.raises(KeyError):
        get_task("does_not_exist")
