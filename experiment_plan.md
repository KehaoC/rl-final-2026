# PPO算法复现与博弈论拓展实验计划

> **课程**: 强化学习与博弈论
> **选题**: Proximal Policy Optimization Algorithms (Schulman et al., 2017)
> **论文链接**: https://arxiv.org/abs/1707.06347

---

## 一、项目概述

### 1.1 选题背景

PPO (Proximal Policy Optimization) 是OpenAI于2017年提出的策略梯度算法，通过限制策略更新幅度来保证训练稳定性。其核心思想是在TRPO的基础上，用简单的clipped surrogate objective替代复杂的约束优化，在保持性能的同时大幅降低实现难度。

### 1.2 项目目标

1. **基础复现 (40%)**: 实现PPO核心算法，复现论文关键实验结果
2. **深入分析 (40%)**: 超参数敏感性分析、消融实验
3. **创新拓展 (20%)**: 将PPO应用于博弈论场景，分析其在竞争环境中的行为

### 1.3 创新点预设

- **博弈论视角**: 将PPO应用于多智能体竞争环境，分析自我对弈中的策略演化
- **纳什均衡分析**: 在简单矩阵博弈中验证PPO学习到的策略与理论纳什均衡的关系
- **奖励结构鲁棒性**: 对比PPO在合作vs竞争奖励结构下的表现差异

---

## 二、理论基础

### 2.1 PPO核心公式

**Clipped Surrogate Objective**:
```
L^CLIP(θ) = E_t [ min( r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t ) ]
```

其中:
- `r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)` 为策略比率
- `A_t` 为优势函数估计 (通常使用GAE)
- `ε` 为clip参数，论文默认0.2

**完整优化目标**:
```
L^CLIP+VF+S(θ) = E_t [ L^CLIP(θ) - c1 * L^VF(θ) + c2 * S[π_θ](s_t) ]
```

### 2.2 与博弈论的联系

- **策略优化 ↔ 最优响应**: PPO的策略更新可视为对当前环境的最优响应计算
- **自我对弈 ↔ 虚拟博弈**: Self-Play PPO本质上是一种fictitious play的神经网络近似
- **策略限制 ↔ 博弈稳定性**: Clip机制防止策略剧烈变化，类似于博弈论中的保守策略更新

---

## 三、实验设计

### 3.1 实验环境配置

```yaml
硬件要求:
  - GPU: NVIDIA GPU (推荐RTX 3060及以上)
  - RAM: 16GB+
  - 存储: 10GB+

软件环境:
  - Python: 3.9+
  - PyTorch: 2.0+
  - Gymnasium: 0.29+
  - PettingZoo: 1.24+ (多智能体环境)
  - Stable-Baselines3: 2.0+ (参考实现)
  - Weights & Biases: 实验追踪
```

### 3.2 实验分为三个阶段

```
┌─────────────────────────────────────────────────────────────────┐
│                      实验整体架构                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │  阶段一     │    │  阶段二     │    │  阶段三     │         │
│  │  基础复现   │ -> │  消融实验   │ -> │  博弈拓展   │         │
│  │  (2周)      │    │  (1周)      │    │  (1周)      │         │
│  └─────────────┘    └─────────────┘    └─────────────┘         │
│        │                  │                  │                  │
│        v                  v                  v                  │
│  CartPole/Lunar      超参数分析        Self-Play PPO           │
│  HalfCheetah         网络结构          矩阵博弈验证             │
│  Atari (可选)        算法对比          竞争环境分析             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 四、阶段一：基础复现

### 4.1 算法实现清单

```python
# 核心模块结构
src/
├── ppo/
│   ├── __init__.py
│   ├── agent.py          # PPO Agent主类
│   ├── network.py        # Actor-Critic网络
│   ├── buffer.py         # Rollout Buffer
│   ├── utils.py          # GAE计算、归一化等
│   └── trainer.py        # 训练循环
├── envs/
│   ├── wrappers.py       # 环境包装器
│   └── vec_env.py        # 向量化环境
├── experiments/
│   ├── cartpole.py
│   ├── lunar_lander.py
│   ├── mujoco.py
│   └── self_play.py      # 博弈拓展
└── configs/
    └── default.yaml      # 超参数配置
```

### 4.2 复现目标环境

| 环境 | 类型 | 论文基准 | 复现目标 |
|------|------|---------|---------|
| CartPole-v1 | 离散控制 | ~500 (满分) | 达到满分 |
| LunarLander-v2 | 离散控制 | ~200+ | ≥200 |
| HalfCheetah-v4 | 连续控制 | ~3000+ | ≥2500 |
| Hopper-v4 | 连续控制 | ~2500+ | ≥2000 |

### 4.3 关键实现细节

**需要注意的实现细节** (常见坑点):

1. **优势函数归一化**: 对batch内的advantage进行标准化
   ```python
   advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
   ```

2. **Value Loss Clipping**: 可选，防止value function更新过大
   ```python
   value_loss = max((value - returns)^2, (clipped_value - returns)^2)
   ```

3. **正交初始化**: 对网络权重使用正交初始化
   ```python
   nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
   ```

4. **学习率退火**: 线性衰减学习率到0

### 4.4 预期结果图表

需要复现的图表:
- [ ] 学习曲线 (reward vs timesteps)
- [ ] 不同环境的性能对比柱状图
- [ ] 训练过程中的policy entropy变化
- [ ] Value function的拟合误差

---

## 五、阶段二：消融实验与分析

### 5.1 超参数敏感性分析

**实验变量**:

| 超参数 | 默认值 | 测试范围 | 预期影响 |
|--------|--------|---------|---------|
| clip_ratio (ε) | 0.2 | [0.1, 0.2, 0.3, 0.4] | 过小限制学习，过大不稳定 |
| GAE λ | 0.95 | [0.9, 0.95, 0.99, 1.0] | 影响bias-variance权衡 |
| n_epochs | 10 | [3, 5, 10, 20] | 过多导致过拟合 |
| batch_size | 64 | [32, 64, 128, 256] | 影响梯度估计方差 |
| learning_rate | 3e-4 | [1e-4, 3e-4, 1e-3] | 核心超参数 |

**分析方法**:
- 固定其他参数，单独变化一个参数
- 每组实验运行5个随机种子
- 绘制mean ± std的学习曲线

### 5.2 算法对比实验

对比算法:
- **PPO (Clip)**: 本文实现
- **PPO (KL Penalty)**: 论文中的另一变体
- **A2C**: 同步版Actor-Critic
- **TRPO**: PPO的前身 (使用stable-baselines3)

对比指标:
- 最终性能 (final reward)
- 样本效率 (sample efficiency)
- 训练稳定性 (variance across seeds)
- 计算效率 (wall-clock time)

### 5.3 网络结构消融

测试不同网络配置:
```python
networks = [
    {"hidden": [64, 64], "activation": "tanh"},      # 论文默认
    {"hidden": [256, 256], "activation": "relu"},   # 更大网络
    {"hidden": [64, 64, 64], "activation": "relu"}, # 更深网络
    {"hidden": [128], "activation": "tanh"},        # 单隐层
]
```

---

## 六、阶段三：博弈论拓展 (创新部分)

### 6.1 拓展方向：Self-Play PPO

**核心思想**: 将PPO应用于零和博弈的自我对弈训练，分析策略演化过程。

**实验环境** (使用PettingZoo):
- `pettingzoo.classic.connect_four_v3` - 四子棋
- `pettingzoo.atari.pong_v3` - 对战Pong
- `pettingzoo.mpe.simple_adversary_v3` - 追逐博弈

**实验设计**:
```
┌──────────────────────────────────────────────────────────┐
│                  Self-Play PPO Framework                  │
├──────────────────────────────────────────────────────────┤
│                                                          │
│    ┌─────────┐         对弈         ┌─────────┐         │
│    │ Agent A │  <─────────────────> │ Agent B │         │
│    │ (PPO)   │                      │ (PPO)   │         │
│    └────┬────┘                      └────┬────┘         │
│         │                                │              │
│         v                                v              │
│    ┌─────────┐                      ┌─────────┐         │
│    │ Update  │                      │ Update  │         │
│    │ Policy  │                      │ Policy  │         │
│    └─────────┘                      └─────────┘         │
│                                                          │
│    评估指标:                                             │
│    - 对历史版本的胜率                                    │
│    - 策略多样性 (entropy)                               │
│    - 与纳什均衡的距离 (简单博弈)                        │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

### 6.2 拓展方向：矩阵博弈验证

**目标**: 在简单矩阵博弈中验证PPO能否学习到纳什均衡策略

**测试博弈**:

1. **匹配硬币 (Matching Pennies)**
   ```
   纳什均衡: (0.5, 0.5) 混合策略

        | Head | Tail |
   -----|------|------|
   Head |  1,-1| -1,1 |
   Tail | -1,1 |  1,-1|
   ```

2. **石头剪刀布 (Rock-Paper-Scissors)**
   ```
   纳什均衡: (1/3, 1/3, 1/3)
   ```

3. **囚徒困境 (Prisoner's Dilemma)** - 迭代版本
   ```
   观察PPO是否能学习到Tit-for-Tat等策略
   ```

**分析内容**:
- PPO学习到的策略分布
- 收敛到纳什均衡的速度
- 不同初始化的影响
- 与理论值的误差分析

### 6.3 拓展方向：奖励结构鲁棒性

**实验设计**: 分析PPO在不同奖励设计下的表现

| 奖励类型 | 描述 | 预期行为 |
|---------|------|---------|
| Dense Reward | 每步给予奖励 | 学习快，但可能过拟合 |
| Sparse Reward | 仅终止时给奖励 | 学习慢，但更鲁棒 |
| Shaped Reward | 人工设计的势能奖励 | 可能引入偏差 |
| Competitive Reward | 零和博弈奖励 | 策略可能震荡 |

---

## 七、预期问题与解决方案

### 7.1 实现阶段可能遇到的问题

| 问题 | 症状 | 解决方案 |
|------|------|---------|
| 策略崩溃 | reward突然下降 | 检查clip参数，降低学习率 |
| 训练不收敛 | reward持续震荡 | 增加batch size，调整GAE λ |
| Value loss过大 | critic拟合差 | 增加value coefficient，检查归一化 |
| 探索不足 | 陷入局部最优 | 增加entropy bonus |
| 梯度爆炸 | NaN出现 | 梯度裁剪，检查reward scale |

### 7.2 环境相关问题

| 问题 | 解决方案 |
|------|---------|
| MuJoCo安装失败 | 使用mujoco-py替代方案，或改用Box2D环境 |
| 向量化环境慢 | 使用SubprocVecEnv替代DummyVecEnv |
| 内存不足 | 减小rollout buffer长度 |
| GPU利用率低 | 增加并行环境数量 |

### 7.3 复现性问题

确保可复现性的措施:
```python
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
```

---

## 八、实验记录模板

### 8.1 单次实验记录

```markdown
## 实验 #XX: [实验名称]

**日期**: YYYY-MM-DD
**环境**: [环境名称]
**目的**: [实验目的]

### 超参数
| 参数 | 值 |
|-----|---|
| learning_rate | |
| clip_ratio | |
| ... | |

### 结果
- 最终reward:
- 收敛步数:
- 训练时间:

### 观察
[观察到的现象]

### 结论
[得出的结论]

### 问题 & TODO
- [ ] ...
```

### 8.2 对比实验记录

```markdown
## 对比实验: [实验主题]

### 实验设置
- 控制变量:
- 自变量:
- 因变量:

### 结果表格
| 配置 | Metric 1 | Metric 2 | ... |
|-----|---------|---------|-----|
| A   |         |         |     |
| B   |         |         |     |

### 统计显著性
- p-value:
- 置信区间:

### 结论
```

---

## 九、报告结构规划

### 9.1 复现报告大纲 (≥8页)

```
1. 摘要 (0.5页)
   - 研究背景、方法、主要结论

2. 引言 (1页)
   - PPO算法背景
   - 与博弈论的联系
   - 本报告贡献

3. 相关工作 (0.5页)
   - 策略梯度方法发展
   - TRPO → PPO的演进

4. 方法 (2页)
   - PPO算法详解
   - 实现细节
   - 博弈论拓展方法

5. 实验 (3页)
   - 实验设置
   - 基础复现结果
   - 消融实验
   - 博弈论拓展实验

6. 分析与讨论 (1页)
   - 结果分析
   - 与原论文对比
   - 局限性讨论

7. 结论 (0.5页)
   - 总结
   - 未来工作

8. 参考文献

附录: 超参数完整列表、额外实验结果
```

### 9.2 需要包含的图表

**必须图表**:
- [ ] 算法流程图
- [ ] 学习曲线 (多环境)
- [ ] 超参数敏感性热力图
- [ ] 算法对比柱状图

**博弈论拓展图表**:
- [ ] Self-play胜率演化曲线
- [ ] 策略分布可视化 (矩阵博弈)
- [ ] 纳什均衡收敛图

---

## 十、时间规划与里程碑

### 10.1 里程碑检查点

| 阶段 | 检查点 | 交付物 |
|------|--------|-------|
| 阶段一 | PPO基础实现完成 | 代码 + CartPole结果 |
| 阶段一 | MuJoCo复现完成 | 学习曲线对比图 |
| 阶段二 | 消融实验完成 | 超参数分析报告 |
| 阶段三 | 博弈拓展完成 | 拓展实验结果 |
| 最终 | 报告完成 | 完整PDF报告 |

### 10.2 代码提交结构

```
rl-final-2026/
├── README.md              # 项目说明
├── requirements.txt       # 依赖
├── setup.py              # 安装脚本
├── src/                  # 源代码
│   ├── ppo/
│   ├── envs/
│   └── experiments/
├── configs/              # 配置文件
├── scripts/              # 运行脚本
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
├── results/              # 实验结果
│   ├── figures/
│   ├── logs/
│   └── checkpoints/
├── report/               # 报告
│   ├── report.pdf
│   └── report.tex
└── notebooks/            # 分析notebook
    └── analysis.ipynb
```

---

## 十一、参考资源

### 11.1 核心论文
1. Schulman et al., "Proximal Policy Optimization Algorithms", 2017
2. Schulman et al., "Trust Region Policy Optimization", 2015
3. Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation", 2016

### 11.2 参考实现
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
- CleanRL: https://github.com/vwxyzjn/cleanrl
- SpinningUp: https://github.com/openai/spinningup

### 11.3 博弈论相关
- PettingZoo: https://pettingzoo.farama.org/
- OpenSpiel: https://github.com/deepmind/open_spiel

---

## 十二、检查清单

### 12.1 代码质量
- [ ] 代码有清晰注释
- [ ] 关键模块有单元测试
- [ ] 配置与代码分离
- [ ] 支持命令行参数
- [ ] 实验可复现 (seed固定)

### 12.2 实验完整性
- [ ] 基础环境复现成功
- [ ] 与论文结果对比
- [ ] 消融实验完成
- [ ] 博弈论拓展有创新点
- [ ] 多个随机种子实验

### 12.3 报告质量
- [ ] ≥8页
- [ ] 图表清晰专业
- [ ] 有批判性分析
- [ ] 指出与原实现的差异
- [ ] GitHub链接有效

---

*最后更新: 2026-01-16*
