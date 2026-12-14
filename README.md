# mini-SWE-agent · 代码修复中的上下文选择

[作品集项目页](https://fdu-zeus.github.io/projects/mini-swe-agent/) · [设计](docs/design.md) · [实验报告](docs/results.md) · [复现说明](docs/reproduction.md)

当测试输出挤满上下文时，修复 Agent 还需要记住哪些代码和操作？这个项目在 [mini-SWE-agent 2.4.6](https://github.com/SWE-agent/mini-swe-agent) 的模型请求层实现 **Evidence-v1**。每轮先计算完整历史的长度，能放下就全部保留。超出预算时，才根据任务进度、代码修订和证据覆盖情况选择片段。

在 8K 窗口的 10 道测试题中，原版有 8 次因窗口不足退出。Evidence-v1 和简单截断都避免了这类退出，两者也都只修复了 3 题。**避免窗口溢出后，如何把剩余调用用于验证和提交，仍是主要问题。**

## 对照实验

模型为 `glm-5.3-flash`。从 [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) 选取 20 道开发题和 12 道留出题，另从开发集中复用 10 道题进行压力测试。下表按正式提交的补丁计分，修复须同时通过指定缺陷测试和回归测试。

| 策略 | 开发集修复 · 16K | 留出集修复 · 16K | 压力测试修复 · 8K | 压力测试窗口退出 |
|---|---:|---:|---:|---:|
| Original · 完整历史 | 8/20 | 2/12 | 1/10 | 8/10 |
| Truncate · 按预算截断 | 8/19 | 3/12 | 3/10 | 0/10 |
| Evidence-v0 · 早期选择策略 | 0/19 | 1/12 | 0/10 | 0/10 |
| Evidence-v1 · 优先保留完整历史 | 11/20 | 2/12 | 3/10 | 0/10 |

开发集上，v1 比原版多修复 3 题，消耗的 token 增加 42.15%。留出集上，两者各自有 1 道独有成功题，修复总数持平，v1 的 token 消耗增加 19.85%。这批样本尚不足以证明 v1 提高了泛化修复率或节约了成本。

部分策略因服务异常只有 19 道有效结果。方法间的配对统计只比较双方都有效的题目。评测使用 QEMU TCG 虚拟机，环境与官方 Docker 榜单不同。[汇总表](results/frozen_20261114/analysis.json) 和 [逐组指标](results/frozen_20261114/runs.json) 保留了比较所需的分母。

## 先在本地复核结果

使用 Python 3.10 或更新版本，在仓库根目录运行下列命令。只需标准库，无需模型、密钥或 GPU。

```bash
python scripts/verify_repository.py
```

脚本检查 18 份冻结源码的 SHA-256，核对 238 组实验中的 235 组有效结果和 3 组服务异常，并逐项重算分组计数和同题胜负。它不会重新运行修复任务。

## 从一次请求读懂实现

| 环节 | 关键实现 | 可检查的问题 |
|---|---|---|
| 计算预算 | [glm_tokens.py](src/minisweagent/evidence/glm_tokens.py) | 工具定义、聊天模板和输出预留是否都计入窗口？ |
| 决定是否压缩 | [research.py](src/minisweagent/evidence/research.py) · [fit_first.py](src/minisweagent/evidence/fit_first.py) | 历史仍能完整放下时，有没有过早裁剪？ |
| 选择证据 | [progress.py](src/minisweagent/evidence/progress.py) · [coverage.py](src/minisweagent/evidence/coverage.py) · [observed.py](src/minisweagent/evidence/observed.py) | 哪些文件刚读过，哪些证据在修改后可能已经过期？ |
| 执行与评测 | [qemu.py](src/minisweagent/environments/qemu.py) · [run_dev_pilot.py](scripts/evidence/run_dev_pilot.py) | 独立评测环境能否应用提交的补丁并通过测试？ |

建议接着读 [失败案例](docs/failure_analysis.md)。其中有一次提交通过了 18 项回归测试，却仍然没有修复目标缺陷。

## 开发与复现

在 Linux 上安装测试依赖，再运行保留的策略与工具调用测试。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[evidence]' pytest pytest-asyncio
export PYTHONPATH=src:scripts/evidence
export MSWEA_SILENT_STARTUP=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export MSWEA_GLOBAL_CONFIG_DIR=.runtime/test-config
export PRIMARY_FROZEN_CONFIG_DIR=configs/evidence/frozen_20261114/development
python -m pytest tests/evidence tests/models/test_actions_toolcall.py -q
```

缺少外部虚拟机或分词器资产时，相关测试会跳过。真实修复任务还需要独立评测材料和模型服务，详见 [环境准备](docs/reproduction.md) 与 [公开材料范围](docs/artifacts.md)。

上游 Agent 循环和 bash 工具接口沿用 mini-SWE-agent，原作者与授权见 [MIT 许可](LICENSE.md)。本仓库记录推理时的上下文管理实验，结果只对应这里列出的策略和配置。
