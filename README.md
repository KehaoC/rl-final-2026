# PPO算法复现与博弈论拓展

> 强化学习与博弈论课程项目 - PPO (Proximal Policy Optimization) 算法复现

## 项目概述

本项目复现了论文 "Proximal Policy Optimization Algorithms" (Schulman et al., 2017) 中的PPO-Clip算法，并在此基础上进行了博弈论相关的拓展实验。

### 论文信息
- **标题**: Proximal Policy Optimization Algorithms
- **作者**: John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov
- **发表**: arXiv:1707.06347, 2017
- **链接**: https://arxiv.org/abs/1707.06347

## 项目结构

```
强化学习与博弈论/
├── src/
│   ├── ppo/
│   │   ├── agent.py           # PPO Agent核心实现
│   │   ├── network.py         # Actor-Critic网络
│   │   ├── buffer.py          # Rollout Buffer (GAE)
│   │   └── utils.py           # 工具函数
│   ├── envs/
│   │   └── vec_env.py         # 向量化环境
│   └── experiments/
│       ├── run_experiments.py # 实验运行框架
│       ├── ablation.py        # 消融实验
│       ├── matrix_games.py    # 矩阵博弈环境 (纳什均衡验证)
│       └── self_play.py       # Self-Play PPO框架
├── configs/                   # 配置文件
│   ├── default.yaml
│   ├── cartpole.yaml
│   ├── lunarlander.yaml
│   ├── halfcheetah.yaml
│   └── hopper.yaml
├── scripts/
│   ├── train.py               # 训练脚本
│   ├── evaluate.py            # 评估脚本
│   ├── visualize.py           # 可视化脚本
│   ├── generate_figures.py    # 图表生成
│   └── run_all_experiments.py # 完整实验流程
├── results/                   # 实验结果
│   ├── checkpoints/
│   ├── logs/
│   └── figures/
└── report/                    # 复现报告
```

## 快速开始

### 环境安装

```bash
pip install -r requirements.txt
```

### 训练示例

```bash
# CartPole-v1 (简单离散控制)
python scripts/train.py --env CartPole-v1 --total-timesteps 100000

# LunarLander-v3 (中等难度)
python scripts/train.py --env LunarLander-v3 --total-timesteps 1000000

# 使用配置文件
python scripts/train.py --config configs/cartpole.yaml
```

### 评估模型

```bash
python scripts/evaluate.py --checkpoint results/checkpoints/xxx/best_model.pt --env CartPole-v1 --n-episodes 100
```

### 可视化结果

```bash
python scripts/visualize.py --log-dir results/logs/xxx
```

## 算法实现

### 核心公式

**Clipped Surrogate Objective**:
```
L^CLIP(θ) = E_t [ min( r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t ) ]
```

其中:
- `r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)` 为策略比率
- `A_t` 为优势函数估计 (使用GAE)
- `ε = 0.2` 为clip参数

### 关键实现细节

1. **正交初始化**: 对所有网络层使用正交初始化
2. **优势函数归一化**: 对batch内的advantage进行标准化
3. **学习率退火**: 线性衰减学习率
4. **梯度裁剪**: 限制最大梯度范数为0.5

## 实验结果

### 基础复现

| 环境 | 目标分数 | 复现结果 | 训练步数 | 状态 |
|------|---------|---------|---------|------|
| CartPole-v1 | 500 | 500 | 50k | PASS |
| LunarLander-v3 | 200+ | 256.69 | 1M | PASS |
| HalfCheetah-v4 | 2500+ | - | 1M | 需安装MuJoCo |
| Hopper-v4 | 2000+ | - | 1M | 需安装MuJoCo |

### 博弈论拓展实验

#### 矩阵博弈纳什均衡验证

| 博弈 | 理论纳什均衡 | PPO学习结果 |
|------|-------------|-------------|
| 石头剪刀布 | (1/3, 1/3, 1/3) | TBD |
| 匹配硬币 | (0.5, 0.5) | TBD |
| 囚徒困境 (Tit-for-Tat对手) | 合作 | TBD |

#### Self-Play PPO

- 支持与历史版本对弈
- Elo评分追踪
- 策略演化分析

## 超参数配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| learning_rate | 3e-4 | 学习率 |
| gamma | 0.99 | 折扣因子 |
| gae_lambda | 0.95 | GAE参数 |
| clip_ratio | 0.2 | PPO裁剪参数 |
| n_epochs | 10 | 每次更新的epoch数 |
| batch_size | 64 | 小批量大小 |
| value_coef | 0.5 | 价值损失系数 |
| entropy_coef | 0.01 | 熵奖励系数 |

## 参考资料

- [原论文](https://arxiv.org/abs/1707.06347)
- [OpenAI Spinning Up](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- [CleanRL](https://github.com/vwxyzjn/cleanrl)

## 许可证

MIT License
