"""Unit tests for catmof.get_stable_mofs."""

import pandas as pd
import pytest

from catmof.get_stable_mofs import (
    check_list_equivalence,
    get_combined_activation_thermal_data,
    get_confident_preds,
    get_confident_preds_activation_only,
    get_confident_preds_thermal_only,
    get_stable_mofs,
    get_stable_mofs_w_unique_mcenv,
    get_stable_mofs_w_unique_mcenv_random,
    _get_uniq_mcenv_representatives,
)


# check_list_equivalence

def test_check_list_equivalence_identical_lists():
    assert check_list_equivalence([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) is True


def test_check_list_equivalence_within_tolerance():
    assert check_list_equivalence([1.0, 2.0], [1.0 + 1e-9, 2.0]) is True


def test_check_list_equivalence_outside_tolerance():
    assert check_list_equivalence([1.0, 2.0], [1.5, 2.0]) is False


# get_confident_preds (defaults: lse_cutoff=0.19, lsd_cutoff=0.21)

def _make_combined_df():
    # A confident; B fails lse; C fails lsd; D exactly at lse cutoff (excluded).
    return pd.DataFrame({
        "name": ["A", "B", "C", "D"],
        "activation_lse": [0.10, 0.30, 0.10, 0.19],
        "activation_flag": [1, 1, 1, 1],
        "activation_flag_proba": [0.9, 0.9, 0.9, 0.9],
        "thermal_lsd": [0.10, 0.10, 0.50, 0.10],
        "thermal_T": [400.0, 400.0, 400.0, 400.0],
    })


def test_get_confident_preds_keeps_only_confident_rows():
    assert list(get_confident_preds(_make_combined_df())["name"]) == ["A"]


def test_get_confident_preds_boundary_is_excluded():
    assert "D" not in list(get_confident_preds(_make_combined_df())["name"])


def test_get_confident_preds_custom_cutoffs():
    result = get_confident_preds(_make_combined_df(), lse_cutoff=0.4, lsd_cutoff=0.6)
    assert set(result["name"]) == {"A", "B", "C", "D"}


# get_stable_mofs (default T_threshold=300)

def _make_confident_df():
    # W stable; X fails flag; Y at threshold (excluded); Z low T.
    return pd.DataFrame({
        "name": ["W", "X", "Y", "Z"],
        "activation_lse": [0.1, 0.1, 0.1, 0.1],
        "activation_flag": [1, 0, 1, 1],
        "activation_flag_proba": [0.9, 0.9, 0.9, 0.9],
        "thermal_lsd": [0.1, 0.1, 0.1, 0.1],
        "thermal_T": [350.0, 350.0, 300.0, 250.0],
    })


def test_get_stable_mofs_keeps_flagged_and_hot():
    assert list(get_stable_mofs(_make_confident_df())["name"]) == ["W"]


def test_get_stable_mofs_threshold_is_strict():
    assert "Y" not in list(get_stable_mofs(_make_confident_df())["name"])


def test_get_stable_mofs_custom_threshold():
    # At 240, all flagged MOFs above 240 pass (W, Y, Z); only X (flag 0) drops.
    result = get_stable_mofs(_make_confident_df(), T_threshold=240)
    assert set(result["name"]) == {"W", "Y", "Z"}


# single-track confidence filters

def test_get_confident_preds_activation_only():
    df = pd.DataFrame({"name": ["A", "B"], "lse": [0.10, 0.30]})
    assert list(get_confident_preds_activation_only(df)["name"]) == ["A"]


def test_get_confident_preds_thermal_only():
    df = pd.DataFrame({"name": ["A", "B"], "scaled_latent_10NN": [0.10, 0.30]})
    assert list(get_confident_preds_thermal_only(df)["name"]) == ["A"]


# get_combined_activation_thermal_data (uses tmp_path for on-disk CSVs)

def test_get_combined_activation_thermal_data_merges(tmp_path):
    solvent = tmp_path / "solvent.csv"
    thermal = tmp_path / "thermal.csv"
    pd.DataFrame({
        "name": ["A", "B"], "lse": [0.1, 0.2],
        "predicted": [1, 0], "probability": [0.9, 0.4],
    }).to_csv(solvent, index=False)
    pd.DataFrame({
        "name": ["A", "B"], "scaled_latent_10NN": [0.05, 0.15],
        "predicted": [400.0, 350.0],
    }).to_csv(thermal, index=False)

    combined = get_combined_activation_thermal_data(str(solvent), str(thermal))

    assert list(combined["name"]) == ["A", "B"]
    assert list(combined["activation_flag"]) == [1, 0]
    assert list(combined["thermal_T"]) == [400.0, 350.0]
    assert set(combined.columns) == {
        "name", "activation_lse", "activation_flag",
        "activation_flag_proba", "thermal_lsd", "thermal_T",
    }


def test_get_combined_activation_thermal_data_mismatch_raises(tmp_path):
    solvent = tmp_path / "solvent.csv"
    thermal = tmp_path / "thermal.csv"
    pd.DataFrame({
        "name": ["A", "B"], "lse": [0.1, 0.2],
        "predicted": [1, 0], "probability": [0.9, 0.4],
    }).to_csv(solvent, index=False)
    pd.DataFrame({
        "name": ["B", "A"], "scaled_latent_10NN": [0.05, 0.15],
        "predicted": [400.0, 350.0],
    }).to_csv(thermal, index=False)

    with pytest.raises(ValueError):
        get_combined_activation_thermal_data(str(solvent), str(thermal))


# _get_uniq_mcenv_representatives: first occurrence per unique vector, in order

def test_uniq_mcenv_representatives_dedupes_identical_vectors():
    stable_mofs = ["A", "B", "C"]
    mc_racs_list = [[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]]  # A == C
    assert _get_uniq_mcenv_representatives(stable_mofs, mc_racs_list, [0, 1, 2]) == ["A", "B"]


def test_uniq_mcenv_representatives_order_picks_representative():
    stable_mofs = ["A", "B", "C"]
    mc_racs_list = [[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]]  # A == C
    # Visiting C first makes C the representative.
    assert _get_uniq_mcenv_representatives(stable_mofs, mc_racs_list, [2, 1, 0]) == ["C", "B"]


# dedup wrappers (mc-RAC vectors read from a solvent CSV via 'mc' columns)

def _write_solvent_csv(path, rows):
    # 'mc-*' columns are the mc-RAC vector; extra non-mc column is ignored.
    pd.DataFrame(rows).to_csv(path, index=False)


def test_get_stable_mofs_w_unique_mcenv_keeps_highest_T(tmp_path):
    solvent = tmp_path / "solvent.csv"
    _write_solvent_csv(solvent, {
        "name": ["A", "B", "C"],
        "mc-1": [1.0, 1.0, 9.0],   # A and B share a vector; C differs
        "mc-2": [2.0, 2.0, 9.0],
        "other": [0, 0, 0],
    })
    stable_df = pd.DataFrame({"name": ["A", "B", "C"], "thermal_T": [310.0, 400.0, 320.0]})

    result = get_stable_mofs_w_unique_mcenv(stable_df, str(solvent))

    # From the A/B duplicate, B (higher T) is kept; C stays.
    assert set(result["name"]) == {"B", "C"}


def test_get_stable_mofs_w_unique_mcenv_random_is_reproducible(tmp_path):
    solvent = tmp_path / "solvent.csv"
    _write_solvent_csv(solvent, {
        "name": ["A", "B", "C"],
        "mc-1": [1.0, 1.0, 9.0],
        "mc-2": [2.0, 2.0, 9.0],
    })
    stable_df = pd.DataFrame({"name": ["A", "B", "C"]})

    r1 = get_stable_mofs_w_unique_mcenv_random(stable_df, str(solvent), random_state=42)
    r2 = get_stable_mofs_w_unique_mcenv_random(stable_df, str(solvent), random_state=42)

    # One of the A/B duplicate plus C; same seed -> identical result.
    assert list(r1["name"]) == list(r2["name"])
    assert len(r1) == 2
    assert "C" in list(r1["name"])
