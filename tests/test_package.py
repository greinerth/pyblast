from __future__ import annotations

import importlib.metadata

import pyblast as m


def test_version():
    assert importlib.metadata.version("pyblast") == m.__version__
