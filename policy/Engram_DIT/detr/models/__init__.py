# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
from .detr_vae import build as build_vae


def build_engram_dit_model(args):
    return build_vae(args)
