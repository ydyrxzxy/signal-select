"""newsig —— 新信号筛选算法（v0.2 实现）。

独立实现，不依赖 D:\\MenSAD 的代码；只读取其数据用于评测。
分层:
    data.synth     合成数据引擎（9 个已知族 + 3 个未见类；类物理损伤、混合）
    data.build     特征构建 / repr 构建 / 检测数据集构建
    features.*     谱宏观特征 + 梳状 CP 检测器 + 双路表征（谱图/CP lag 剖面）
    models.*       融合模型、分层共形、四合一开集、EVT、双路神经模型、学习式检测器
    decision.*     物理一致性融合 + 决策策略 v2 + 审计/漂移
    detect.*       多信号分割（学习式检测器 / 能量剪接）、航迹跟踪、流式检测
    pipeline       Analyzer：IQ → 判定/证据/需求（含 MenSAD 兼容键）
    eval.*         分层评测、统计保证（LTT/ACI）、消融、协议与漂移报告
    scripts.*      训练/评测/构建/导出/交付页脚本
    serve          本机分析服务（交付工作台「自选数据」实时推理）
    taxonomy       族名/中文名/标签/默认采样数量的单一真源
    config         仓库路径与默认超参数（支持 NEWSIG_* 环境变量覆盖）
"""

__version__ = "0.2.13"
