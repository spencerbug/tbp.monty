import os
import pytest

_TRIED = False
_AVAILABLE = False
_REASON = None


def habitat_available():
    global _TRIED, _AVAILABLE, _REASON
    if _TRIED:
        return _AVAILABLE
    _TRIED = True
    try:
        import habitat_sim  # noqa: F401
    except Exception as e:  # import failed outright
        _REASON = f"habitat_sim import failed: {e}"  # noqa: PLW0603
        _AVAILABLE = False
        return False
    # Try creating a minimal simulator context to catch EGL failures early
    try:
        from habitat_sim import Simulator, Configuration, SimulatorConfiguration, AgentConfiguration
        sim_cfg = SimulatorConfiguration()
        sim_cfg.scene_id = "NONE"  # synthetic scene
        agent_cfg = AgentConfiguration()
        cfg = Configuration(sim_cfg, [agent_cfg])
        sim = Simulator(cfg)
        sim.close()
        _AVAILABLE = True
    except Exception as e:  # context creation failed (often EGL)
        _REASON = f"habitat_sim context creation failed: {e}"  # noqa: PLW0603
        _AVAILABLE = False
    return _AVAILABLE


def skip_if_no_habitat():
    if not habitat_available():
        pytest.skip(_REASON or "habitat_sim not available")
