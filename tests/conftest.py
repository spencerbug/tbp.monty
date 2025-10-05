"""Test configuration: conditional skipping of Habitat tests based on runtime probe.

If habitat-sim (including an EGL/GL context) cannot be initialized, only tests
that rely on Habitat will be skipped. Otherwise all tests run.

Force skipping (simulate unavailable) by setting MONTY_DISABLE_HABITAT=1.
Force enabling (run even if probe fails) with MONTY_FORCE_HABITAT=1.
"""

import os
import pytest
from tests.utils.skip_habitat import habitat_available

_FORCE_ENABLE = os.environ.get("MONTY_FORCE_HABITAT") in ("1", "true", "True")
_FORCE_DISABLE = os.environ.get("MONTY_DISABLE_HABITAT") in ("1", "true", "True")
_HABITAT_OK = False

def pytest_configure(config):  # noqa: D401
    global _HABITAT_OK
    if _FORCE_ENABLE:
        _HABITAT_OK = True
    elif _FORCE_DISABLE:
        _HABITAT_OK = False
    else:
        _HABITAT_OK = habitat_available()


def pytest_collection_modifyitems(config, items):  # noqa: D401
    if _HABITAT_OK:
        return
    skip_marker = pytest.mark.skip(reason="Habitat-sim unavailable (context probe failed)")
    habitat_keywords = {
        "habitat_",  # habitat_sim_test, habitat_data_test, habitat_transform_test
        "graph_learning_test",
        "graph_building_test",
        "policy_test",
        "evidence_lm_test",
        "sensor_module_test",
        "custom_actions_test",
        "base_config_test",
        "run_test",
        "run_parallel_test",
        "profile_experiment_mixin_test",
        "tacto_test",
        "resampling_hypotheses_updater_test",
    }
    for item in items:
        nid = item.nodeid
        if any(k in nid for k in habitat_keywords):
            item.add_marker(skip_marker)
