
from tbp.monty.frameworks.environments.embodied_environment import (
    ActionSpace,
    EmbodiedEnvironment,
)

class HabitatEmbodiedEnvironment(EmbodiedEnvironment):
    """Habitat environment compatible with Monty.

    Note:
        `habitat-sim` and `habitat-lab` dependencies are not installed by default.
        Install `habitat` extra dependencies if you want to use `habitat` environment
    """

    def __init__(self, config: Any):
        """Initialize the Habitat environment.

        Args:
            config: The configuration object for the Habitat environment.
        """
        super().__init__()
        try:
            import habitat
        except ImportError as e:
            raise ImportError(
                "Please install the 'habitat' extra to use the HabitatEmbodiedEnv."
            ) from e

        self._env = habitat.Env(config=config)

    @property
    def action_space(self) -> ActionSpace:
        return self._env.action_space

    def add_object(
        self,
        name: str,
        position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        semantic_id: Optional[str] = None,
        enable_physics: Optional[bool] = False,
        object_to_avoid=False,
        primary_target_object=None,
    ):
        raise NotImplementedError("Adding objects is not supported in Habitat.")

    def step(self, action: Action) -> Dict[str, Any]:
        observation = self._env.step(action)
        return observation

    def remove_all_objects(self):
        raise NotImplementedError("Removing objects is not supported in Habitat.")