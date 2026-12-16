# Dual-Clip PPO

[![AAAI 2020](https://img.shields.io/badge/AAAI-2020-blue.svg)](https://ojs.aaai.org/index.php/AAAI/article/view/6144)
[![arXiv:1912.09729](https://img.shields.io/badge/arXiv-1912.09729-b31b1b.svg)](https://arxiv.org/abs/1912.09729)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official lightweight reference implementation and ecosystem index for **Dual-Clip PPO**, introduced in [*Mastering Complex Control in MOBA Games with Deep Reinforcement Learning*](https://arxiv.org/abs/1912.09729) (Ye et al., AAAI 2020).

Dual-Clip PPO was originally introduced for large-scale asynchronous RL, where the original HoK game environment and training stack were proprietary. As its negative-advantage lower bound (`c = 3`) has recently become standard across open-source LLM RL frameworks (such as `veRL`'s `clip_ratio_c`) and GRPO/DAPO pipelines, this repository provides a clean standalone PyTorch reference implementation, a mapping to modern LLM RL codebases, and the canonical citation.

## Overview

In standard Proximal Policy Optimization (PPO-Clip; [Schulman et al., 2017](https://arxiv.org/abs/1707.06347)), the clipped surrogate objective is:

```math
L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\Big(r_t(\theta)\hat{A}_t,\; \mathrm{clip}\big(r_t(\theta),\, 1-\epsilon_{\text{low}},\, 1+\epsilon_{\text{high}}\big)\hat{A}_t\Big) \right]
```

where $`r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}`$ is the importance sampling ratio.

When the advantage is negative ($`\hat{A}_t \lt 0`$) and the importance ratio is large ($`r_t(\theta) \gg 1 + \epsilon_{\text{high}}`$), standard PPO clipping **does not bound the objective**:

```math
\min\big(r_t(\theta)\hat{A}_t,\; (1+\epsilon_{\text{high}})\hat{A}_t\big) = r_t(\theta)\hat{A}_t \longrightarrow -\infty
```

In large-scale asynchronous, off-policy, or stale-rollout RL—including modern distributed LLM RLVR and GRPO training—this unbounded regime can cause destructive gradient spikes and training instability.

**Dual-Clip PPO** (Ye et al., AAAI 2020, Eq. 5) extends standard PPO-Clip by adding a lower bound $`c \cdot \hat{A}_t`$ (with $`c \gt 1`$, typically $`c = 3.0`$) whenever $`\hat{A}_t \lt 0`$, preventing excessively large policy updates while preserving standard PPO behavior elsewhere.

Dual-Clip PPO was further validated at larger scale in full 5v5 MOBA games, with large-scale ablation studies reported in [*Towards Playing Full MOBA Games with Deep Reinforcement Learning*](https://arxiv.org/abs/2011.12692) (Ye et al., NeurIPS 2020).

## Mathematical Formulation

```math
L^{\text{Dual-Clip}}(\theta) = \hat{\mathbb{E}}_t \left[ \mathbb{I}(\hat{A}_t \ge 0)\, L^{\text{CLIP}}_t(\theta) + \mathbb{I}(\hat{A}_t \lt 0)\, \max\big(L^{\text{CLIP}}_t(\theta),\; c\,\hat{A}_t\big) \right]
```

where:
- $`L^{\text{CLIP}}_t(\theta) = \min\big(r_t(\theta)\hat{A}_t,\; \mathrm{clip}(r_t(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_t\big)`$,
- $`c \gt 1`$ is the dual-clip hyperparameter (default $`c = 3.0`$),
- $`\epsilon_{\text{low}}, \epsilon_{\text{high}} \gt 0`$ support both symmetric PPO ($`\epsilon_{\text{low}} = \epsilon_{\text{high}} = \epsilon`$) and asymmetric bounds (e.g., Clip-Higher in DAPO/GRPO).

## Adoption in Modern LLM RL Frameworks

Dual-Clip PPO is widely adopted across major open-source LLM reinforcement learning frameworks:

| Framework | Configuration / Default | Implementation |
| :--- | :--- | :--- |
| [**verl**](https://github.com/verl-project/verl) | `clip_ratio_c = 3.0` (default-on) | [`verl/trainer/ppo/core_algos.py`](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py) |
| [**OpenRLHF**](https://github.com/OpenRLHF/OpenRLHF) | `--actor.dual_clip` | [`openrlhf/models/loss.py`](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/models/loss.py) |
| [**slime**](https://github.com/THUDM/slime) | `--eps-clip-c` | [`slime/utils/ppo_utils.py`](https://github.com/THUDM/slime/blob/main/slime/utils/ppo_utils.py) |
| [**AReaL**](https://github.com/areal-project/AReaL) | `c_clip` | [`areal/utils/functional/functional.py`](https://github.com/areal-project/AReaL/blob/main/areal/utils/functional/functional.py) |
| [**ROLL**](https://github.com/alibaba/ROLL) | `dual_clip_loss` | [`roll/configs/base_config.py`](https://github.com/alibaba/ROLL/blob/main/roll/configs/base_config.py) |
| [**SkyRL**](https://github.com/skyrl-project/SkyRL) | `policy_loss_type: "dual_clip"`, `clip_ratio_c = 3.0` | [`skyrl/backends/skyrl_train/utils/ppo_utils.py`](https://github.com/skyrl-project/SkyRL/blob/main/skyrl/backends/skyrl_train/utils/ppo_utils.py) |
| [**NVIDIA NeMo RL**](https://github.com/NVIDIA-NeMo/RL) | `ratio_clip_c` | [`nemo_rl/algorithms/loss/clipped_pg.py`](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/algorithms/loss/clipped_pg.py) |

## Usage

```python
import torch
from dual_clip_ppo import dual_clip_ppo_loss

# Example token-level tensors for LLM RLVR / GRPO: [batch_size, seq_len]
log_probs = torch.randn(4, 16, requires_grad=True)
old_log_probs = log_probs.detach() + 0.1 * torch.randn(4, 16)
advantages = torch.randn(4, 16)
response_mask = torch.ones(4, 16)

loss, metrics = dual_clip_ppo_loss(
    log_probs=log_probs,
    old_log_probs=old_log_probs,
    advantages=advantages,
    response_mask=response_mask,
    clip_ratio_low=0.2,
    clip_ratio_high=0.28,  # supports asymmetric bounds
    clip_ratio_c=3.0,
)
loss.backward()
print(loss.item(), metrics)
```

Run the unit tests:

```bash
python3 test_dual_clip_ppo.py
```

## Citation

If you use Dual-Clip PPO in your research or framework, please cite:

```bibtex
@inproceedings{ye2020mastering,
  title     = {Mastering Complex Control in MOBA Games with Deep Reinforcement Learning},
  author    = {Ye, Deheng and Liu, Zhao and Sun, Mingfei and Shi, Bei and Zhao, Peilin and Wu, Hao and Yu, Hongsheng and Yang, Shaojie and Wu, Xipeng and Guo, Qingwei and Chen, Qiaobo and Yin, Yinyuting and Zhang, Hao and Shi, Tengfei and Wang, Liang and Fu, Qiang and Yang, Wei and Huang, Lanxiao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  volume    = {34},
  number    = {04},
  pages     = {6672--6679},
  year      = {2020},
  doi       = {10.1609/aaai.v34i04.6144},
  url       = {https://arxiv.org/abs/1912.09729}
}
```

For the NeurIPS 2020 follow-up work evaluating Dual-Clip PPO in full 5v5 MOBA games:

```bibtex
@inproceedings{ye2020towards,
  title={Towards Playing Full {MOBA} Games with Deep Reinforcement Learning},
  author={Ye, Deheng and Chen, Guibin and Zhang, Wen and others},
  booktitle={Advances in Neural Information Processing Systems},
  volume={33},
  pages={621--632},
  year={2020}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
