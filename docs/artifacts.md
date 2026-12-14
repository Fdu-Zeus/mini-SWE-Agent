# 公开材料与校验范围

可以从 [逐组结果](../results/frozen_20261114/runs.json) 复核修复率、窗口退出和 token 用量，也可以从 [冻结配置](../configs/evidence/frozen_20261114/) 查看各策略的预算与开关。任务清单只保留版本、ID 和选择依据。

| 记录 | 可以核对的内容 |
|---|---|
| [执行源码哈希](../provenance/executed_source_sha256.json) | 18 份核心源码与实验时的 SHA-256 是否一致 |
| [公开材料哈希](../provenance/published_sha256.json) | 结果、配置和来源记录是否发生变更 |
| [开发集配置变更](../provenance/development_config_publication.json) · [留出集配置变更](../provenance/heldout_config_publication.json) | 原始配置与公开配置的差异 |
| [归档清单](../provenance/artifact_manifest.json) | 实验归档与二进制资产包的文件名、字节数和摘要 |

原始轨迹、评测输入、标准补丁、模型权重、令牌、SSH 凭据、虚拟机磁盘与离线依赖包均未随仓库提供。归档清单记录历史文件的摘要，无法据此下载或还原这些文件。

公开版保留原有 MIT 署名与实验核心代码，精简上游通用测试和轨迹示例，移除特定服务的诊断与默认连接信息。示例配置沿用历史环境变量名 `CFFF_API_KEY`，实际服务地址由使用者提供。这些整理工作没有生成新的模型评测结果。
