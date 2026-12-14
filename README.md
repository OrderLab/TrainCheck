<div align="center">
<picture>
  <img alt="TrainCheck logo" width="55%" src="https://raw.githubusercontent.com/OrderLab/TrainCheck/main/docs/assets/images/traincheck_logo.png">
</picture>
<h1>TrainCheck: Invariant Checking for AI Training</h1>

[![Chat on Discord](https://img.shields.io/badge/Discord-Join%20us-5865F2?logo=discord&logoColor=white)](https://discord.gg/ZvYewjsQ9D)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/OrderLab/TrainCheck)

</div>

TrainCheck catches silent training bugs by learning what a healthy run does, then checking a new run against those learned invariants. It works by tracing PyTorch API calls and model state changes, so you can inspect training behavior before a loss curve or final metric tells you something went wrong.

## Install

Use Python 3.10 or newer. In the environment that runs your training script,
[install PyTorch](https://pytorch.org/get-started/locally/) for your CPU or GPU,
then install TrainCheck from [PyPI](https://pypi.org/project/traincheck/):

```bash
python -m pip install traincheck
traincheck-collect --help
```

See the [Installation Guide](https://orderlab.io/TrainCheck/installation-guide/)
for environment setup and a source install. If you are on TrainCheck 0.2.0
and use model tracking with SGD momentum, upgrade with
`python -m pip install --upgrade traincheck`. The fix in
[#177](https://github.com/OrderLab/TrainCheck/pull/177) is included in
[TrainCheck 0.2.1](https://pypi.org/project/traincheck/0.2.1/).

## Quick Start

New to TrainCheck? Start with the [guided example](https://orderlab.io/TrainCheck/5-min-tutorial/),
which provides both scripts and shows how to interpret a real training issue.

For your own pipeline, choose a short reference run that you trust and a
comparable target run. In the commands below, `reference.py` and `target.py`
are your scripts (or the same script run with different settings), and `model`
is the Python variable that holds your model. Replace these names to match
your code.

```bash
# Record a known-good run and infer its invariants.
traincheck-collect --pyscript reference.py --models-to-track model --output-dir reference_trace
traincheck-infer -f reference_trace -o invariants.json

# Record the target run, then check it offline.
traincheck-collect --pyscript target.py --models-to-track model --invariants invariants.json --output-dir target_trace
traincheck-check -f target_trace -i invariants.json --output-dir check_results
```

Open `check_results/report.html` for a summary. A rule that never triggered did
not establish that the target run behaved correctly. Start with short runs and
inspect which rules actually ran before moving to a long training job.

The [workflow guide](https://orderlab.io/TrainCheck/usage-guide/) covers live
checking, step sampling, and how to choose a representative reference.

## Learn More

- [CLI reference](https://orderlab.io/TrainCheck/instr/) describes trace-collection options.
- [Technical Documentation](https://orderlab.io/TrainCheck/technical-doc/) describes invariants, trace representation, and implementation details.

## Status

TrainCheck is under active development. Please join our [Discord server](https://discord.gg/ZvYewjsQ9D), [file a GitHub issue](https://github.com/OrderLab/TrainCheck/issues), or email [traincheck@umich.edu](mailto:traincheck@umich.edu).

## Contributing

We welcome contributions. See [Contributing to TrainCheck](https://github.com/OrderLab/TrainCheck/blob/main/CONTRIBUTING.md) for setup and contribution guidance.

## License

TrainCheck is licensed under the [Apache License 2.0](https://github.com/OrderLab/TrainCheck/blob/main/LICENSE).

## Citation

If TrainCheck is relevant to your work, please cite our paper:

```bib
@inproceedings{TrainCheckOSDI2025,
  author = {Jiang, Yuxuan and Zhou, Ziming and Xu, Boyu and Liu, Beijie and Xu, Runhui and Huang, Peng},
  title = {Training with Confidence: Catching Silent Errors in Deep Learning Training with Automated Proactive Checks},
  booktitle = {Proceedings of the 19th USENIX Symposium on Operating Systems Design and Implementation},
  series = {OSDI '25},
  month = {July},
  year = {2025},
  address = {Boston, MA, USA},
  publisher = {USENIX Association},
}
```

## Artifact Evaluation

OSDI AE members should use the [TrainCheck AE Guide](https://github.com/OrderLab/TrainCheck/blob/main/docs/ae.md).
