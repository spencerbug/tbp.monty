# benchmarks/configs/sdr_single_column_ycb.py
from dataclasses import asdict
from tbp.monty.frameworks.config_utils.config_args import (
    CSVLoggingConfig, MontyArgs, SurfaceAndViewMontyConfig,
)
from tbp.monty.frameworks.config_utils.make_dataset_configs import (
    EnvironmentDataloaderPerObjectArgs, ExperimentArgs, PredefinedObjectInitializer,
)
from tbp.monty.frameworks.experiments.pretraining_experiments import PretrainingExperiment  # or your runner
from tbp.monty.frameworks.environments import embodied_data as ED

# 1) Environment + dataset (Habitat-backed YCB)
ycb_root = "${MONTY_DATA:-~/tbp/data}/habitat"
object_names = ["003_cracker_box", "004_sugar_box"]  # start small

env_args = ED.EnvironmentArgs(
    dataset_root=ycb_root,
    # other Habitat scene/render params if exposed by Monty’s wrappers
)

init_args = PredefinedObjectInitializer(object_names=object_names)

loader_args = EnvironmentDataloaderPerObjectArgs(
    environment_args=env_args,
    object_initializer=init_args,
    steps_per_episode=200,   # e.g., a small scan
    episodes_per_object=3,
    seed=123,
)

# 2) Model (swap in your SDR single-column LM + sensor adapter)
monty_args = MontyArgs(
    sensor_modules=[
        {
            "cls": "tbp.monty.frameworks.sensors.viewport_sensor.ViewportSensor",  # or your TorusProjectionSensorAdapter wrapper
            "args": {"fov_deg": 45, "resolution": [128, 128]},
        }
    ],
    learning_modules=[
        {
            "cls": "tbp.monty.frameworks.sdr.learning_single.SDRLearningModuleSingle",
            "args": {
                "D": 4096, "P": 2048, "M": 4,
                "K_f": 82, "K_g_per_module": 10,
                "eta_fp": 0.1, "eta_pf": 0.1, "eta_pp": 0.05,
                "gamma_fp": 1e-3, "gamma_pf": 1e-3, "gamma_pp": 5e-4,
                # pass any encoder/phase/assoc params you defined
            },
            "sensor_idx": 0,
        }
    ],
    motor_system={
        "cls": "tbp.monty.frameworks.motors.systems.GridTorusMotorSystem",
        "args": {"max_step": 0.1}
    },
)

# 3) Logging
log_cfg = CSVLoggingConfig(log_dir="~/tbp/results/monty/sdr_ycb_demo")

# 4) Experiment
exp = PretrainingExperiment(  # or your experiment harness
    exp_args=ExperimentArgs(
        name="sdr_single_column_ycb",
        dataloader_args=loader_args,
        monty_args=monty_args,
        logging_config=log_cfg,
    )
)

def get_config():
    # Many tutorials use asdict(exp) to hand it to the runner
    return asdict(exp)
