# CACL-E-Full

`CACL-E-Full` 是面向正式实验的完整版本实现目录。

它与现有的轻量实验线分工如下：

- `CACL-E-BackboneB`：轻量稳定基线
- `CACL-E-Final`：当前可运行的轻量最终版
- `CACL-E-Full`：恢复更多原始 CACL 关键机制后的正式版主线

当前目录的目标不是继续在轻量骨架上打补丁，而是逐步恢复以下能力：

1. 更严格的数据协议与 split 对齐
2. 更接近原始 CACL 的异质图建模
3. 子图采样与社区驱动训练流程
4. 更完整的社区检测与 cross-view 对比学习
5. 在完整主干上叠加最终的 CACL-E 创新模块

当前已完成的第一阶段骨架：

1. 官方 split/label 异质图构图入口
2. Stage-1 异质图编码器
3. Stage-1 监督训练脚本
4. processed tensor 严格对齐脚本
5. Stage-2 子图采样与社区子图训练骨架
6. Stage-3 可训练社区检测模块与联合训练入口

当前仍保留的一项实验风险：

1. 如果没有 `user_id_map.pkl/json/pt` 这类索引文件，processed tensor 仍无法被完全可信地对齐到官方 full graph。

当前推荐的正式做法：

1. 不再依赖旧的 `processed_data/des_tensor.pt` 和 `processed_data/tweets_tensor.pt` 作为最终实验输入。
2. 直接从原始 `train/dev/support/test.json + edge.csv + split.csv + label.csv + node.json` 重新生成正式特征。
3. 使用 `scripts/preprocess_twibot20_raw_features.py` 输出严格按 `graph["user"].raw_id` 对齐的：
   - `des_tensor.pt`
   - `tweets_tensor.pt`
   - `user_id_map.json`
   - `preprocess_report.json`

推荐使用顺序：

1. 先用 `scripts/build_twibot20_full_graph.py` 构建官方 split 图，或者直接在预处理脚本里自动构图。
2. 用 `scripts/preprocess_twibot20_raw_features.py` 从原始 JSON 重新生成正式文本特征。
3. 用 `scripts/train_cacle_full_stage1.py` 跑 Full 版第一阶段基线。
4. 在环境稳定后，再用 `scripts/train_cacle_full_stage2.py` 跑 `NeighborLoader + 社区子图` 的第二阶段骨架。
5. 如果要继续逼近原始 CACL，再用 `scripts/train_cacle_full_stage3.py` 跑“社区边重构 + 社区子图联合训练”骨架。
6. `scripts/align_twibot20_processed_tensors.py` 仅保留给旧实验迁移，不再建议作为正式主线。

当前 Stage-2 已具备：

1. `NeighborLoader` 异质邻居采样
2. sampled graph 内的 Louvain 社区划分
3. 社区子图拆分
4. 子图双视图增强
5. 分类损失 + sampled InfoNCE
6. `community / matched / matched_hard` 三种训练模式切换

当前 Stage-2 仍未恢复：

1. 原始 `CD_model` 那套边重构与编码器联动
2. 原始论文风格的社区编码同步机制
3. 更完整的 `CD_model + cross-view + hard-sample` 联动链路

当前 Stage-3 已具备：

1. 可训练用户社区编码器
2. 用户关系重构损失
3. 基于社区嵌入的社区划分
4. 预测增强边注入子图训练
5. 社区损失与检测损失联合优化

目录约定：

- `docs/`：设计文档、恢复清单、实验记录
- `configs/`：后续训练配置
- `data/`：数据处理与加载模块
- `models/`：模型模块
- `scripts/`：训练与评估脚本

当前优先级请见：

- `docs/CACL-E-Full模块恢复清单.md`
