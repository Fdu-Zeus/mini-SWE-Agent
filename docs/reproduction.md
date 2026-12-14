# 从统计复核到真实任务

## 本地可以完成的检查

在仓库根目录执行 `python scripts/verify_repository.py`，只需 Python 标准库。脚本读取 [冻结配置](../configs/evidence/frozen_20261114/) 与 [实验汇总](../results/frozen_20261114/)，核对源码哈希、聚合表、配对结果与异常计数。

如要运行策略测试，请按 [README](../README.md) 的步骤安装依赖。Linux 上的 [历史测试报告](../provenance/validation_linux_20261114.txt) 记录了当时的 129 项通过和 15 项跳过。缺少虚拟机、分词器或真实轨迹的测试会有条件地跳过。

## 重新执行真实修复任务

运行模型实验需要另行准备外部资产，并会产生模型服务用量。

1. 在独立 Linux 工作目录准备 QEMU TCG、`qemu-img`、SSH、gpgv 和镜像制作工具。[虚拟机脚本](../scripts/evidence/linux_vm.py) 依赖 `.runtime/isolation/qemu/prefix` 中的二进制和依赖目录结构。原实验单台虚拟机使用 2 个虚拟 CPU 和 4 GiB 内存。
2. 按 [任务清单](../configs/evidence/cohorts/) 指定的数据版本和代码提交准备任务仓库、运行依赖与评测输入。Agent 只接收公开题目，独立评测器保留测试夹具和标准补丁。
3. 准备与 [分词器资产清单](../provenance/tokenizer_asset_manifest.json) 相符的文件，校验三个文件及清单本身的 SHA-256。分词器和聊天模板差异都会改变预算判断。
4. 在独立环境验证原始代码出现预期的缺陷测试失败、标准补丁通过全部指定测试、测试夹具保持不变。另行验证模型服务支持工具调用，确认本地 token 计数与服务返回值一致。

## 生成实验配置

在当前 shell 中将 `MODEL_BASE_URL` 设置为自备的模型服务地址，`TOKENIZER_DIR` 指向已验证的分词器目录。示例通过 `CFFF_API_KEY` 读取凭据。不要将密钥放进 URL、配置或日志。

```bash
python scripts/evidence/configure_run.py \
  --template configs/evidence/examples/evidence_v1.yaml \
  --base-url "$MODEL_BASE_URL" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --output .runtime/configs/evidence_v1.yaml
```

此步只生成配置。使用完整监督器时，另需通过 `--key-file` 指向项目外仅本人可读的凭据文件。

## 在就绪的虚拟机运行

替换示例中的任务 ID、已验证虚拟机路径和新的输出目录后再执行。

```bash
PYTHONPATH=src:scripts/evidence python -m minisweagent.run.evidence_vm_tokens \
  --config .runtime/configs/evidence_v1.yaml \
  --issue artifacts/tasks/NEW_TASK/issue.txt \
  --vm-run .runtime/isolation/linux_vm/runs/VERIFIED_CLEAN_RUN \
  --output artifacts/experiments/NEW_UNIQUE_RUN \
  --task-id NEW_TASK
```

批量入口见 [run_research_campaign.py](../scripts/evidence/run_research_campaign.py) 和 [supervise_full_research.py](../scripts/evidence/supervise_full_research.py)。历史调度器沿用原实验的预算和计费假设，请先核对自备服务的实际用量限制。真实评测还依赖 [未公开的外部资产](artifacts.md)，重新运行可能因服务后端变化得到不同结果。
