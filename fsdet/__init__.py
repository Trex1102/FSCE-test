# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

from detectron2 import _C

from .utils.env import setup_environment

setup_environment()


__all__ = ["_C"]

__version__ = "0.1"
