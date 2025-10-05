# benchmarks/configs/sdr_single_column_readout_demo.py
#
# Benchmark config for: SDR single-column unsupervised training + readout evaluation
# Task: 2-object (mug vs banana) readout on frozen SDR representations
#
# Run examples:
#   python -m tbp.monty.frameworks.runners.experiment_runner --config benchmarks.configs.sdr_single_column_readout_demo:get_train_config
#   python -m tbp.monty.frameworks.runners.experiment_runner --config benchmarks.configs.sdr_single_column_readout_demo:get_eval_config
#
# After training, run the readout script you add under sdr/eval_readout.py to fit/evaluate the readout head
# using the dumped episode representations and CSV logs.

from dataclasses import asdict
from tbp.monty.frameworks.config_utils.config_args import (
    CSVLoggingConfig,
    MontyArgs,
)
from tbp.monty.frameworks.config_utils.make_dataset_configs import (
    EnvironmentDataloaderPerObjectArgs,
    ExperimentArgs,
    PredefinedObjectInitializer,
)
from tbp.monty.frameworks.experiments.pretraining_experiments import MontySupervisedObjectPretrainingExperiment

from benchmarks.configs.names import SDRExperiments

# ---------------------------------------------------------------------
# DATA / OBJECTS
# ---------------------------------------------------------------------
# Expect YCB assets rendered via Habitat in your data root. Set MONTY_DATA env var if needed.
YCB_ROOT = "${MONTY_DATA:-~/tbp/data}/habitat"
OBJECTS = ["025_mug", "011_banana"]

# Train split (unsupervised): more episodes to let A_* stabilize
loader_args_train = EnvironmentDataloaderPerObjectArgs(
    environment_args={"dataset_root": YCB_ROOT, "seed": 123},
    object_initializer=PredefinedObjectInitializer(object_names=OBJECTS),
    steps_per_episode=64,
    episodes_per_object=50,
    seed=123,
)

# Eval split (freeze SDR; only dump reps + CSV; readout trained externally on frozen reps)
loader_args_eval = EnvironmentDataloaderPerObjectArgs(
    environment_args={"dataset_root": YCB_ROOT, "seed": 456},
    object_initializer=PredefinedObjectInitializer(object_names=OBJECTS),
    steps_per_episode=64,
    episodes_per_object=20,
    seed=456,
)

# ---------------------------------------------------------------------
# MODEL (Single-column SDR)
# ---------------------------------------------------------------------
# Swap class paths if your fork uses different module names.
monty_args = MontyArgs(
    sensor_modules=[
        {
            # Use your torus adapter if you have it; the viewport sensor is fine for a first pass.
            "cls": "tbp.monty.frameworks.sensors.viewport_sensor.ViewportSensor",
            "args": {"fov_deg": 45, "resolution": [128, 128]},
        }
    ],
    learning_modules=[
        {
            "cls": "tbp.monty.frameworks.sdr.learning_single.SDRLearningModuleSingle",
            "sensor_idx": 0,
            "args": {
                # Encoder / feature SDR
                "D": 4096,
                "K_f": 82,  # ~2%
                # Phase (grid) SDR
                "phase": {
                    "M": 4,
                    "B_per_module": 512,
                    "K_per_module": 10,  # ~2%
                    "dt": 0.05,
                    "R_seed": 7,  # optional: rotation matrices per module init seed
                },
                # Associative maps + sparsity budgets
                "assoc": {
                    "K_FP": 32,
                    "K_PF": 32,
                    "K_PP": 12,
                    "K_FF": 16,
                    "eta_fp": 0.10,
                    "eta_pf": 0.10,
                    "eta_pp": 0.05,
                    "eta_ff": 0.05,
                    "gamma_fp": 1e-3,
                    "gamma_pf": 1e-3,
                    "gamma_pp": 5e-4,
                    "gamma_ff": 1e-3,
                },
                # Fusion weights (logit add)
                "fusion": {
                    "alpha": 1.0,   # motion prior
                    "beta": 1.0,    # feature evidence
                    "logit_clip": 12.0,
                },
                # Expose additional debug/dump toggles from your module if available
                "debug": {
                    "export_logits": True,
                    "export_sdrs": True,
                },
            },
        }
    ],
    # Minimal motor loop; active sensing is optional here—scripted scans also fine.
    motor_system={
        "cls": "tbp.monty.frameworks.motors.systems.GridTorusMotorSystem",
        "args": {"max_step": 0.10, "jitter": 0.0},
    },
    motor_policy={
        "cls": "tbp.monty.frameworks.motors.policies.ActiveSensingPolicySingle",
        "args": {"lookahead": 1, "w_info": 1.0, "w_loop": 0.3, "w_cost": 0.05},
    },
    # Counterfactual + metrics logger (extended to write reconstruction + self-consistency CSV)
    logger_cls_list=[
        "tbp.monty.frameworks.sdr.logger_counterfactual.CounterfactualCanvasLogger"
    ],
)

# ---------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------
log_cfg_train = CSVLoggingConfig(
    log_dir="~/tbp/results/monty/sdr_readout/train",
    # CSV rows at episode end with columns described in your updated logger
    flush_every_n=1,
)
log_cfg_eval = CSVLoggingConfig(
    log_dir="~/tbp/results/monty/sdr_readout/eval",
    flush_every_n=1,
)

# Optional: pass logger params via experiment args (if your logger reads them)
LOGGER_PARAMS = {
    # counterfactual canvas rendering options
    "topk_phase_for_canvas": 5,
    "topk_features_per_cell": 64,
    "canvas_hit_thr": 0.35,
    # reconstruction/self-consistency metrics toggles
    "compute_reconstruction": True,
    "compute_self_consistency": True,
    # dump per-step fields if you want finer analysis
    "dump_per_step_jsonl": False,
}

# ---------------------------------------------------------------------
# EXPERIMENTS
# ---------------------------------------------------------------------
train_exp = MontySupervisedObjectPretrainingExperiment(
    exp_args=ExperimentArgs(
        name="sdr_single_column_readout_train",
        dataloader_args=loader_args_train,
        monty_args=monty_args,
        logging_config=log_cfg_train,
        # Forward logger params through ExperimentArgs.extra if your runner supports it
        extra={"logger_params": LOGGER_PARAMS, "dump_episode_reps": True},
        seed=123,
    )
)

eval_exp = MontySupervisedObjectPretrainingExperiment(
    exp_args=ExperimentArgs(
        name="sdr_single_column_readout_eval",
        dataloader_args=loader_args_eval,
        monty_args=monty_args,
        logging_config=log_cfg_eval,
        extra={"logger_params": LOGGER_PARAMS, "dump_episode_reps": True},
        seed=456,
    )
)

# ---------------------------------------------------------------------
# CONFIG ENTRYPOINTS
# ---------------------------------------------------------------------
def get_train_config():
    """
    Unsupervised training run.
    Produces:
      - learned A_* matrices and encoder state (checkpoint),
      - per-episode CSV with reconstruction + self-consistency metrics,
      - optional episode-level representation dumps for readout training.
    """
    return asdict(train_exp)

def get_eval_config():
    """
    Frozen eval run (no learning updates).
    Produces:
      - per-episode CSV and frozen episode representations for readout evaluation.
    """
    return asdict(eval_exp)

CONFIGS = get_eval_config()