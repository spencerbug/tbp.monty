![](docs/figures/overview/logo.png)

# Welcome to the Monty Repository!

*An open-source, sensorimotor learning system following the principles of the neocortex.*

[![](https://github.com/thousandbrainsproject/tbp.monty/actions/workflows/monty.yml/badge.svg)](https://github.com/thousandbrainsproject/tbp.monty/actions/workflows/monty.yml)

This repository contains the first implementation of a **sensorimotor learning system** from the **Thousand Brains Project**. We lovingly call it **Monty** after Vernon Mountcastle, who proposed cortical columns as a repeating functional unit across the neocortex.

This is an open-source project that was initially started at Numenta. The Thousand Brains Project is now an independent non-profit, partially funded by the Gates Foundation.

Please find our [**full documentation** here](https://thousandbrainsproject.readme.io/)

Our [**API documentation** here](https://api-monty.thousandbrains.org).

# Getting Started

You can find detailed instructions on how to install the project requirements and how to get started [here](https://thousandbrainsproject.readme.io/docs/getting-started)

## Runtime Environment Variables (Rendering / Tests)

Some components (Habitat-based simulations and the spherical SDR demo) rely on an OpenGL/EGL context. The simulator can be steered via environment variables:

| Variable | Purpose | Default |
|----------|---------|---------|
| `MONTY_HABITAT_GPU_ID` | Select GPU device id for habitat-sim | `0` |
| `MONTY_HABITAT_FORCE_CPU` | Force CPU/software rendering (`gpu_device_id=-1`) | unset |
| `MONTY_FORCE_HABITAT` | Force-run habitat tests even if probe fails | unset |
| `MONTY_DISABLE_HABITAT` | Force-skip habitat tests regardless of probe | unset |

Typical headless (software) fallback setup:
```
apt-get update && apt-get install -y libegl1 libgl1-mesa-dri libglx-mesa0
export MONTY_HABITAT_FORCE_CPU=1
pytest -q
```

To re-enable all habitat tests after provisioning EGL/GPU:
```
MONTY_FORCE_HABITAT=1 pytest -q
```

## SDR Single-Column Spherical Demo

An experimental sparse distributed representation (SDR) single-column prototype can be invoked via benchmarks:
```
python benchmarks/run.py --experiments sdr_single_column_spherical_demo
```
It produces step and episode metrics under `outputs/sdr_single/` (CSV). This path currently bypasses the standard experiment scaffolding for faster iteration.

# Current Performance
We regularly evaluate this system against a set of sensorimotor tasks, summarized in the **[benchmark experiments](./benchmarks/configs/)**. Any time a functional change is made to the code, these experiments are rerun, and results are updated.

You can find our current performance on these benchmarks as well as an explanation of them [here](https://thousandbrainsproject.readme.io/docs/benchmark-experiments).


# Contributing

Are you interested in contributing? Check out our tips and guidelines [here](https://thousandbrainsproject.readme.io/docs/contributing).

Before contributing, please sign our Contributor License Agreement (CLA). You can find the CLA and guidelines [here]( https://thousandbrainsproject.readme.io/docs/contributor-license-agreement).

# Disclaimer
This is not production-ready code. It is an **early beta version** that is under active development. This early beta version is functional but evolving. Expect frequent changes as we develop core features.

You can find a list of the systems **current capabilities and application criteria** [here](https://thousandbrainsproject.readme.io/docs/application-criteria).

You can find our **project road map** and details on the next features we are working on [here](https://thousandbrainsproject.readme.io/docs/project-roadmap).

# More Information and Updates
As mentioned above, we have extensive **documentation** of this project [here](https://thousandbrainsproject.readme.io/).

[![](docs/figures/overview/docs_screenshot.png)](https://thousandbrainsproject.readme.io/)

We also publish our meeting recordings on **YouTube** on the [Thousand Brains Project channel](https://www.youtube.com/@thousandbrainsproject).

[![](docs/figures/overview/youtube_screenshot.png)](https://www.youtube.com/@thousandbrainsproject)

If you want to use this code, contribute to it, ask questions or propose ideas, please consider joining [our discourse channel](https://thousandbrains.discourse.group/).

[![](docs/figures/overview/discourse_screenshot.png)](https://thousandbrains.discourse.group/)

If you would like to receive updates, follow us on [Bluesky](https://bsky.app/profile/1000brainsproj.bsky.social) or [Twitter](https://x.com/1000brainsproj) or [LinkedIn](https://www.linkedin.com/company/thousand-brains-project/).

If you have further questions or suggestions for collaborations, don't hesitate to contact us directly at **info@thousandbrains.org**.

# Citing the Project
If you're writing a publication that references the Thousand Brains Project, please cite 

[TBP white paper](https://arxiv.org/abs/2412.18354):
```
@misc{thousandbrainsproject2024,
      title={The Thousand Brains Project: A New Paradigm for Sensorimotor Intelligence},
      author={Viviane Clay and Niels Leadholm and Jeff Hawkins},
      year={2024},
      eprint={2412.18354},
}
```


If you would like to refer to Monty's capabilities and advantages over deep learning, please cite

[Thousand-Brains Systems: Sensorimotor Intelligence for Rapid, Robust Learning and Inference](https://arxiv.org/abs/2507.04494):
```
@misc{leadholm2025thousandbrainssystemssensorimotorintelligence,
      title={Thousand-Brains Systems: Sensorimotor Intelligence for Rapid, Robust Learning and Inference}, 
      author={Niels Leadholm and Viviane Clay and Scott Knudstrup and Hojae Lee and Jeff Hawkins},
      year={2025},
      eprint={2507.04494},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2507.04494}, 
}
```

If you would like to reference the theory behind this novel AI approach, here you can find a list of [neuroscience theory papers](https://thousandbrainsproject.readme.io/docs/further-reading#our-papers).


# License

The MIT License. See the [LICENSE](LICENSE) for details.
