# ACT-FAST 集成与调试总结 (Chat Summary)

## 1. 架构调整与尺寸确认
- **长序列建模**：将连续动作经 FAST Tokenizer 转换为离散 Token 后，序列长度变为 `420` (`chunk_size * state_dim`)。分析确认此长度对 Transformer 很轻松，计算资源完全可以接受。
- **Padding Mask 逻辑**：确认了使用 `np.ones(..., dtype=np.bool_)` 初始全 `True` 然后赋值 `False` 的 Standard Padding Mask 逻辑是正确无误的。
- **Padding 位置编码**：为 Padding 部分也生成位置编码是合理的，因为在 Attention 计算中 `src_key_padding_mask` 会将这些位置的分数设为负无穷，直接屏蔽掉。
- **Query 数量设置**：为了做非自回归（Non-Autoregressive）并行解码，设置 Query 数量为 420（最大 Token 序列长度）是标准做法。

## 2. 核心代码修复 (从 L1 回归走向交叉熵分类)
模型处理离散 Token 必须使用**多分类任务**机制，而不是标量回归：
1. **预测头修改 (`detr_vae.py`)**：
   - 原：`self.action_head = nn.Linear(hidden_dim, 1)` 或者 MLP(out_dim=1)
   - 改：`self.action_head = nn.Linear(hidden_dim, 2049)` （输出整个词表大小的概率分布：2048 Tokens + 1 EOS）。
2. **损失函数重构 (`act_policy.py` 训练阶段)**：
   - 弃用了原来的 `L1_loss`。
   - 采用：`F.cross_entropy(a_hat.view(-1, 2049), target_tokens.view(-1), ignore_index=-100)`。把 pad 对应的标签设为 -100 自动忽略。
3. **推理采样重构 (`act_policy.py` 测试阶段)**：
   - 抛弃了按连续数值先乘 `2048` 然后取 round 的离奇解码。
   - 采用：`token_ids = output.argmax(dim=-1)` 沿着词表维度直接取最大概率的 Token ID 进行截断和解码。
   - 命令行参数解析修复：修改 `imitate_episodes.py` 中 `--kl_weight` 由 `type=int` 为 `type=float`。

## 3. 训练排错与调参分析
- **Loss 类型切换导致的尺度失衡**：从 L1 换成 CrossEntropy 后，主体 Loss 数值从极小（比如0.1）变大（比如起步7.2），原有的 `kl_weight = 10` 会导致 KL 惩罚占据 88% 的比例，强制网络摆烂降低 KL，而不管 CE Loss（不学动作）。
- **过拟合排查**：在 `kl_weight = 0.1` 训练至 6000 步时，发现典型的 U型验证曲线，在 1800-2000 步左右达到验证集最优 (过拟合现象)。建议测试阶段舍弃最后 6000 步的 `last_policy.ckpt` 选用 2000 步左右的 `best_ckpt`。
- **KL 坍塌 / 确定性策略**：目前 CVAE 的 KL 散度下降极快并贴近 0，用户已知悉并接受其目前作为**确定性策略（Deterministic Policy）**发光发热的能力。后续若有需求，可用 KL Annealing 或 KL Margin 手段增强隐变量多模态能力。
