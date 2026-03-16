# Engram_DIT 最小训练框架说明

本目录已重构为 **单模型框架**（仅 `Engram_DIT`），去除了 `ACT/CNNMLP` 的训练分支逻辑。

## 1. 训练入口
- 文件：`imitate_episodes.py`
- 功能：
  - 读取任务配置与数据集
  - 组装 `policy_config`
  - 训练/验证/保存 checkpoint
  - 可选评估 rollout

## 2. 策略层（你主要改这里）
- 文件：`act_policy.py`
- 核心类：
  - `EngramDITPolicy`：训练前向 + 损失（`l1 + kl_weight * kl`）
  - `Engram_DIT`：部署包装（归一化、反归一化、temporal aggregation）

如果你要修改损失函数、前向输出形式、推理动作聚合方式，优先改这个文件。

## 3. 模型构建层（你改网络结构这里）
- 文件：`detr/main.py`
  - 统一入口：`build_engram_dit_model_and_optimizer`
- 文件：`detr/models/detr_vae.py`
  - 网络定义：`DETRVAE`
  - 构建函数：`build(args)`

如果你要改 backbone、transformer、latent、query 机制，改 `detr/models/detr_vae.py`。

## 4. 可调参数位置
- 训练命令参数：`imitate_episodes.py` 的 argparse
- 默认训练脚本：`train.sh`
- 部署参数模板：`deploy_policy.yml`

常用参数：
- `chunk_size`：动作序列长度 / query 数
- `state_dim`：动作维度
- `hidden_dim`、`dim_feedforward`、`enc_layers`、`dec_layers`、`nheads`
- `kl_weight`、`lr`、`weight_decay`

## 5. 运行方式
训练：
```bash
bash train.sh <task_name> <task_config> <expert_data_num> <seed> <gpu_id>
```

评估：
```bash
python imitate_episodes.py --eval ...
```
或使用 `eval.sh`（已改为 Engram_DIT 路径）。

## 6. 建议改模型流程
1. 先在 `detr/models/detr_vae.py` 改网络结构
2. 在 `act_policy.py` 对齐新输出与损失
3. 在 `imitate_episodes.py` 增加/修改超参数传递
4. 小 epoch 快速验证后再长训
