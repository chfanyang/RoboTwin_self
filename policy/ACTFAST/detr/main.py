# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import argparse
from pathlib import Path

import numpy as np
import torch
from .models import build_ACT_model, build_CNNMLP_model,build_ACTFAST_model

import IPython

e = IPython.embed


def get_args_parser():
    parser = argparse.ArgumentParser("Set transformer detector", add_help=False)
    parser.add_argument("--lr", default=1e-4, type=float)  # will be overridden
    parser.add_argument("--lr_backbone", default=1e-5, type=float)  # will be overridden
    parser.add_argument("--batch_size", default=2, type=int)  # not used
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--epochs", default=300, type=int)  # not used
    parser.add_argument("--lr_drop", default=200, type=int)  # not used
    parser.add_argument(
        "--clip_max_norm",
        default=0.1,
        type=float,  # not used
        help="gradient clipping max norm",
    )

    # Model parameters
    # * Backbone
    parser.add_argument(
        "--backbone",
        default="resnet18",
        type=str,  # will be overridden
        help="Name of the convolutional backbone to use",
    )
    parser.add_argument(
        "--dilation",
        action="store_true",
        help="If true, we replace stride with dilation in the last convolutional block (DC5)",
    )
    parser.add_argument(
        "--position_embedding",
        default="sine",
        type=str,
        choices=("sine", "learned"),
        help="Type of positional embedding to use on top of the image features",
    )
    parser.add_argument(
        "--camera_names",
        default=[],
        type=list,  # will be overridden
        help="A list of camera names",
    )

    # * Transformer
    parser.add_argument(
        "--enc_layers",
        default=4,
        type=int,  # will be overridden
        help="Number of encoding layers in the transformer",
    )
    parser.add_argument(
        "--dec_layers",
        default=6,
        type=int,  # will be overridden
        help="Number of decoding layers in the transformer",
    )
    parser.add_argument(
        "--dim_feedforward",
        default=2048,
        type=int,  # will be overridden
        help="Intermediate size of the feedforward layers in the transformer blocks",
    )
    parser.add_argument(
        "--hidden_dim",
        default=256,
        type=int,  # will be overridden
        help="Size of the embeddings (dimension of the transformer)",
    )
    parser.add_argument("--dropout", default=0.1, type=float, help="Dropout applied in the transformer")
    parser.add_argument(
        "--nheads",
        default=8,
        type=int,  # will be overridden
        help="Number of attention heads inside the transformer's attentions",
    )
    # parser.add_argument('--num_queries', required=True, type=int, # will be overridden
    #                     help="Number of query slots")#AGGSIZE
    parser.add_argument("--pre_norm", action="store_true")

    # * Segmentation
    parser.add_argument(
        "--masks",
        action="store_true",
        help="Train segmentation head if the flag is provided",
    )

    # repeat args in imitate_episodes just to avoid error. Will not be used
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--onscreen_render", action="store_true")
    parser.add_argument("--ckpt_dir", action="store", type=str, help="ckpt_dir", required=True)
    parser.add_argument(
        "--policy_class",
        action="store",
        type=str,
        help="policy_class, capitalize",
        required=True,
    )
    parser.add_argument("--task_name", action="store", type=str, help="task_name", required=True)
    parser.add_argument("--seed", action="store", type=int, help="seed", required=True)
    parser.add_argument("--num_epochs", action="store", type=int, help="num_epochs", required=True)
    parser.add_argument("--kl_weight", action="store", type=float, help="KL Weight", required=False)
    parser.add_argument("--chunk_size", action="store", type=int, help="chunk_size", required=False)
    parser.add_argument("--temporal_agg", action="store_true")
    parser.add_argument("--state_dim", action="store", type=int, help="state dim", required=True)
    parser.add_argument("--save_freq", action="store", type=int, help="save ckpt frequency", required=False, default=6000)
    # parser.add_argument('--num_queries',type=int, required=True)
    # parser.add_argument('--actionsByQuery',type=int, required=True)

    return parser


def build_ACT_model_and_optimizer(args_override, RoboTwin_Config=None):
    if RoboTwin_Config is None:
        parser = argparse.ArgumentParser("DETR training and evaluation script", parents=[get_args_parser()])
        args = parser.parse_args()
        for k, v in args_override.items():#利用传入的字典args_override覆盖默认参数
            setattr(args, k, v)
    else:
        args = RoboTwin_Config

    print("\n" + "-"*10 + " ACT Model Configuration " + "-"*10)
    for k, v in sorted(vars(args).items()):
        print(f"{k:25}: {v}")
    print("-" * 45 + "\n")

    model = build_ACT_model(args)
    model.cuda()

    param_dicts = [
        {
            "params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
        },
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,
        },
    ]#这里是进行参数分组机制，模型不同部分使用不同的学习率。这是认定backbone由于具有预训练权重，而其它部分是随机初始化，所以backbone使用较低的学习率，以此防止预训练权重被破坏。#TODO 虽然设计上是这样，但是这里两个都是1e-5
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)#PyTorch 优化器（如 AdamW）可以接收一个字典列表作为输入，而不仅仅是一个参数列表。当优化器接收到 param_dicts 时，它会为内部的每一个组维护独立的超参数状态，第一组就是使用传递给构造函数的默认学习率，第二组就是使用字典里指定的学习率

    return model, optimizer


def build_CNNMLP_model_and_optimizer(args_override):
    parser = argparse.ArgumentParser("DETR training and evaluation script", parents=[get_args_parser()])
    args = parser.parse_args()

    for k, v in args_override.items():
        setattr(args, k, v)

    model = build_CNNMLP_model(args)
    model.cuda()

    param_dicts = [
        {
            "params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
        },
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)

    return model, optimizer


def build_ACTFAST_model_and_optimizer(args_override, RoboTwin_Config=None):
    if RoboTwin_Config is None:
        parser = argparse.ArgumentParser("DETR training and evaluation script", parents=[get_args_parser()])
        args = parser.parse_args()
        for k, v in args_override.items():#利用传入的字典args_override覆盖默认参数
            setattr(args, k, v)
    else:
        args = RoboTwin_Config

    print("\n" + "-"*10 + " ACTFAST Model Configuration " + "-"*10)
    for k, v in sorted(vars(args).items()):
        print(f"{k:25}: {v}")
    print("-" * 45 + "\n")

    model = build_ACTFAST_model(args)
    model.cuda()

    param_dicts = [
        {
            "params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
        },
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,
        },
    ]#这里是进行参数分组机制，模型不同部分使用不同的学习率。这是认定backbone由于具有预训练权重，而其它部分是随机初始化，所以backbone使用较低的学习率，以此防止预训练权重被破坏。#TODO 虽然设计上是这样，但是这里两个都是1e-5
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)#PyTorch 优化器（如 AdamW）可以接收一个字典列表作为输入，而不仅仅是一个参数列表。当优化器接收到 param_dicts 时，它会为内部的每一个组维护独立的超参数状态，第一组就是使用传递给构造函数的默认学习率，第二组就是使用字典里指定的学习率

    return model, optimizer
