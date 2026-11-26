"""Tests for Phase 7.1 explainability dependency decoupling.

Verifies that:
1. Feature mapping and the FastAPI runtime do not eagerly import matplotlib or seaborn.
2. ChurnSHAPExplainer and inference utilities operate cleanly without matplotlib/seaborn.
3. PEP 562 lazy loading in churn.explainability preserves exports and __all__.
4. Backward compatibility with 'explainability' root export is preserved.
5. Plotting functions raise informative ImportErrors when matplotlib/seaborn are absent.
6. Plotting functions continue to function properly when visualization libraries are available.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


def test_feature_mapping_subprocess_no_matplotlib():
    """Verify that importing feature_mapping in a clean Python process does not load matplotlib."""
    code = (
        "import sys\n"
        "from churn.explainability.feature_mapping import clean_feature_name, ORIGINAL_FEATURE_NAMES\n"
        "assert 'matplotlib' not in sys.modules, f'matplotlib was loaded: {list(sys.modules.keys())}'\n"
        "assert 'seaborn' not in sys.modules, f'seaborn was loaded: {list(sys.modules.keys())}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Subprocess failed with stderr:\n{result.stderr}"


def test_fastapi_app_imports_without_matplotlib():
    """Verify that the FastAPI runtime app.main loads cleanly in a mock environment without matplotlib."""
    code = (
        "import sys\n"
        "sys.modules['matplotlib'] = None\n"
        "sys.modules['seaborn'] = None\n"
        "import app.main\n"
        "assert app.main.app is not None\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"FastAPI app failed to load without matplotlib:\n{result.stderr}"


def test_shap_explainer_imports_without_matplotlib():
    """Verify that ChurnSHAPExplainer can be imported and initialized without matplotlib."""
    code = (
        "import sys\n"
        "sys.modules['matplotlib'] = None\n"
        "sys.modules['seaborn'] = None\n"
        "from churn.explainability.shap_explainer import ChurnSHAPExplainer\n"
        "from churn.explainability import ChurnSHAPExplainer as CSE2\n"
        "assert ChurnSHAPExplainer is CSE2\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"ChurnSHAPExplainer failed to import without matplotlib:\n{result.stderr}"


def test_pep562_lazy_exports_accessible():
    """Verify that all symbols declared in churn.explainability.__all__ are accessible."""
    import churn.explainability as ce

    expected_all = [
        "ORIGINAL_FEATURE_NAMES",
        "ChurnSHAPExplainer",
        "aggregate_shap_by_original_feature",
        "clean_feature_name",
        "compute_encoded_feature_importance",
        "compute_top_tree_interactions",
        "explain_representative_cohort",
        "explain_single_customer",
        "generate_global_importance_reports",
        "get_encoded_to_original_mapping",
        "get_original_to_encoded_indices",
        "plot_aggregated_importance",
        "plot_beeswarm",
        "plot_customer_force",
        "plot_customer_waterfall",
        "plot_dependence",
        "plot_feature_contribution_distributions",
        "plot_global_importance",
    ]

    assert set(ce.__all__) == set(expected_all)
    for name in expected_all:
        attr = getattr(ce, name)
        assert attr is not None, f"Export {name} resolved to None"

    dir_names = dir(ce)
    for name in expected_all:
        assert name in dir_names, f"Export {name} missing from dir(churn.explainability)"


def test_pep562_invalid_attribute():
    """Verify that accessing a non-existent attribute raises AttributeError."""
    import churn.explainability as ce

    with pytest.raises(AttributeError, match="has no attribute 'non_existent_symbol'"):
        _ = ce.non_existent_symbol


def test_backward_compatibility_root_explainability():
    """Verify that 'from explainability import *' works and exports all symbols."""
    code = (
        "import explainability\n"
        "from explainability import *\n"
        "assert 'ChurnSHAPExplainer' in globals()\n"
        "assert 'clean_feature_name' in globals()\n"
        "assert 'plot_beeswarm' in globals()\n"
        "assert len(explainability.__all__) == 18\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Backward-compatibility root import failed:\n{result.stderr}"


def test_compute_top_tree_interactions_without_matplotlib():
    """Verify compute_top_tree_interactions works without matplotlib."""
    code = (
        "import sys, numpy as np\n"
        "sys.modules['matplotlib'] = None\n"
        "sys.modules['seaborn'] = None\n"
        "from churn.explainability.explanation_utils import compute_top_tree_interactions\n"
        "interactions = np.zeros((3, 2, 2))\n"
        "interactions[0, 0, 1] = 0.5\n"
        "df = compute_top_tree_interactions(interactions, ['f1', 'f2'], top_n=1)\n"
        "assert len(df) == 1\n"
        "assert df.iloc[0]['feature_1'] == 'f1'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"compute_top_tree_interactions failed without matplotlib:\n{result.stderr}"


def test_explain_single_customer_without_matplotlib():
    """Verify explain_single_customer works without matplotlib."""
    code = (
        "import sys, numpy as np, pandas as pd\n"
        "sys.modules['matplotlib'] = None\n"
        "sys.modules['seaborn'] = None\n"
        "from churn.explainability.local_explanations import explain_single_customer\n"
        "cust = pd.Series({'tenure': 5, 'MonthlyCharges': 70.0})\n"
        "res = explain_single_customer(\n"
        "    customer_raw=cust,\n"
        "    customer_id='cust-001',\n"
        "    shap_values_row=np.array([0.1, -0.05]),\n"
        "    base_value=0.25,\n"
        "    predicted_probability=0.30,\n"
        "    feature_names=['num__tenure', 'num__MonthlyCharges'],\n"
        "    transformed_values=np.array([5.0, 70.0]),\n"
        ")\n"
        "assert res['customer_id'] == 'cust-001'\n"
        "assert res['risk_tier'] == 'Medium Risk (Actionable Churn Threat)'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"explain_single_customer failed without matplotlib:\n{result.stderr}"


def test_plotting_functions_raise_informative_importerror():
    """Verify that plotting functions raise clear ImportErrors when matplotlib/seaborn are absent."""
    code = (
        "import sys\n"
        "sys.modules['matplotlib'] = None\n"
        "sys.modules['seaborn'] = None\n"
        "from churn.explainability.explanation_utils import plot_dependence\n"
        "from churn.explainability.global_explanations import (\n"
        "    plot_beeswarm,\n"
        "    plot_global_importance,\n"
        "    plot_aggregated_importance,\n"
        "    plot_feature_contribution_distributions,\n"
        ")\n"
        "from churn.explainability.local_explanations import (\n"
        "    plot_customer_waterfall,\n"
        "    plot_customer_force,\n"
        "    explain_representative_cohort,\n"
        ")\n"
        "\n"
        "funcs = [\n"
        "    (plot_dependence, (None, 'a', None, 'out.png')),\n"
        "    (plot_beeswarm, (None, 'out.png')),\n"
        "    (plot_global_importance, (None, 'out.png')),\n"
        "    (plot_aggregated_importance, (None, 'out.png')),\n"
        "    (plot_feature_contribution_distributions, (None, [], 'out.png')),\n"
        "    (plot_customer_waterfall, (None, 'c1', 'out.png')),\n"
        "    (plot_customer_force, (None, 'c1', 'out.png')),\n"
        "    (explain_representative_cohort, (None, None, None, 'out.json', 'w', 'f')),\n"
        "]\n"
        "for fn, args in funcs:\n"
        "    try:\n"
        "        fn(*args)\n"
        "        raise AssertionError(f'{fn.__name__} did not raise ImportError')\n"
        "    except ImportError as e:\n"
        "        assert 'required' in str(e).lower(), f'Unexpected message in {fn.__name__}: {e}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Plotting guards failed:\n{result.stderr}"


def test_plotting_functions_work_when_dependencies_installed(tmp_path: Path):
    """Verify that plotting functions execute properly when matplotlib is available in dev environment."""
    import shap
    from churn.explainability.explanation_utils import plot_dependence
    from churn.explainability.global_explanations import (
        plot_beeswarm,
        plot_global_importance,
        plot_aggregated_importance,
    )
    from churn.explainability.local_explanations import (
        plot_customer_waterfall,
        plot_customer_force,
    )

    # Create dummy explanation
    n_samples, n_features = 10, 4
    feat_names = ["num__tenure", "num__MonthlyCharges", "cat__Contract_Month-to-month", "num__TotalCharges"]
    values = np.random.RandomState(42).randn(n_samples, n_features) * 0.1
    base_values = np.full(n_samples, 0.25)
    data = np.random.RandomState(42).randn(n_samples, n_features)

    explanation = shap.Explanation(
        values=values,
        base_values=base_values,
        data=data,
        feature_names=feat_names,
    )

    # 1. plot_dependence
    dep_path = tmp_path / "test_dependence.png"
    out = plot_dependence(explanation, "num__tenure", None, dep_path)
    assert out.exists()

    # 2. plot_beeswarm
    bee_path = tmp_path / "test_beeswarm.png"
    out = plot_beeswarm(explanation, bee_path, max_display=4)
    assert out.exists()

    # 3. plot_global_importance
    imp_path = tmp_path / "test_importance.png"
    out = plot_global_importance(explanation, imp_path, max_display=4)
    assert out.exists()

    # 4. plot_aggregated_importance
    agg_df = pd.DataFrame({
        "display_name": ["Tenure", "Monthly Charges"],
        "mean_abs_shap": [0.15, 0.10],
        "importance_pct": [60.0, 40.0],
    })
    agg_path = tmp_path / "test_agg.png"
    out = plot_aggregated_importance(agg_df, agg_path, max_display=2)
    assert out.exists()

    # 5. plot_customer_waterfall
    wf_path = tmp_path / "test_waterfall.png"
    out = plot_customer_waterfall(explanation[0], "cust-01", wf_path, max_display=4)
    assert out.exists()

    # 6. plot_customer_force
    force_path = tmp_path / "test_force.png"
    out = plot_customer_force(explanation[0], "cust-01", force_path)
    assert out.exists()
