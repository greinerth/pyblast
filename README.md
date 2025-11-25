# pyblast

[![Actions Status][actions-badge]][actions-link]
[![Documentation Status][rtd-badge]][rtd-link]

[![PyPI version][pypi-version]][pypi-link]
[![Conda-Forge][conda-badge]][conda-link]
[![PyPI platforms][pypi-platforms]][pypi-link]

[![GitHub Discussion][github-discussions-badge]][github-discussions-link]

<!-- SPHINX-START -->

<!-- prettier-ignore-start -->
[actions-badge]:            https://github.com/greinerth/pyblast/workflows/CI/badge.svg
[actions-link]:             https://github.com/greinerth/pyblast/actions
[conda-badge]:              https://img.shields.io/conda/vn/conda-forge/pyblast
[conda-link]:               https://github.com/conda-forge/pyblast-feedstock
[github-discussions-badge]: https://img.shields.io/static/v1?label=Discussions&message=Ask&color=blue&logo=github
[github-discussions-link]:  https://github.com/greinerth/pyblast/discussions
[pypi-link]:                https://pypi.org/project/pyblast/
[pypi-platforms]:           https://img.shields.io/pypi/pyversions/pyblast
[pypi-version]:             https://img.shields.io/pypi/v/pyblast
[rtd-badge]:                https://readthedocs.org/projects/pyblast/badge/?version=latest
[rtd-link]:                 https://pyblast.readthedocs.io/en/latest/?badge=latest

<!-- prettier-ignore-end -->

# BLAST: Biconvex Limit-Aware System Traversal

BLAST constructs a time-optimal and safe (shortest) path using safe convex sets
from a set of waypoints, while considering the dynamics of the system. The
shortest path is represented by B-Splines; time optimality is achieved by
utilizing an SOCP introduced by
[Verscheure et al.](https://ieeexplore.ieee.org/abstract/document/5256286).
BLAST is a biconvex optimization scheme, which optimizes the shortest path and
the time optimality iteratively.

## Installation (Preliminary)

For local installation a virtual environment like
[uv](https://docs.astral.sh/uv/) is highly recommended.

### For Developers

After installing uv type

```
uv pip install -e . --group dev && pre-commit install
```

This will install the developer dependencies and initialize
[pre-commit](https://pre-commit.com/) hook. For executing unit tests you can
rely on [nox](https://nox.thea.codes/en/stable/):

```
nox -s tests
```

Checkout the **pyproject.toml** file for further dependencies and the general
project settings.
