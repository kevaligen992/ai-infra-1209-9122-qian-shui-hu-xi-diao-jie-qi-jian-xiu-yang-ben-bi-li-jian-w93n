# 潜水呼吸调节器技师推荐正交实验分流与漏气熔断引擎 设计文档

## 1. 项目定位与核心目标

- **应用领域**：AI/ML - 搜索与推荐（A/B 实验正交分流与流量互斥安全熔断）。
- **工程定位**：面向潜水装备维保派单场景的离线自足型实验分流与护栏引擎，整合确定性哈希分桶、跨层互斥优先级仲裁、卡方 SRM 与 Welford 压漂监控、中压漏气自动熔断回切、SQLite WAL 乐观并发发布以及防篡改审计台账。
- **目标场景**：潜店装备主管为 DIN 一级头隔膜、Yoke 一级头高压座及平衡式二级头调节器分派保养技师时，系统依据有效窗口与正交层策略生成可复核的分流裁决单；当检修台回传的中压漏气或自由流返修率超限，护栏自动触发熔断并回切控制组，同步写入哈希链审计凭证。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `diver_req_router` | SHA-256 盐值分桶与 UTC 半开实验窗口校验 | `CLI dispatch` / `POST /api/dispatch` | `src/scuba_reg_ab/diver_req_router/` | `tests/test_diver_req_router.py` |
| `diaphragm_ortho_matrix` | 正交实验层分配与优先级互斥仲裁 | `CLI dispatch` / `POST /api/layers/resolve` | `src/scuba_reg_ab/diaphragm_ortho_matrix/` | `tests/test_diaphragm_ortho_matrix.py` |
| `crackp_srm_watchdog` | 卡方 SRM 样本比监控与 Welford 压漂方差统计 | `CLI guardrail` / `POST /api/watchdog/srm` | `src/scuba_reg_ab/crackp_srm_watchdog/` | `tests/test_crackp_srm_watchdog.py` |
| `freeflow_fault_breaker` | 自由流与中压漏气返修护栏熔断器 | `CLI guardrail` / `POST /api/breaker/evaluate` | `src/scuba_reg_ab/freeflow_fault_breaker/` | `tests/test_freeflow_fault_breaker.py` |
| `scuba_uplift_eval` | 平移 LogSumExp/Softmax 与 CUPED 方差缩减增益估计 | `CLI uplift` / `POST /api/uplift/evaluate` | `src/scuba_reg_ab/scuba_uplift_eval/` | `tests/test_scuba_uplift_eval.py` |
| `reg_exp_registry` | SQLite WAL 乐观锁实验发布、熔断回滚与配置广播 | `CLI registry` / `POST /api/registry/publish` | `src/scuba_reg_ab/reg_exp_registry/` | `tests/test_reg_exp_registry.py` |
| `diver_ab_ledger` | SHA-256 哈希链决策台账、篡改校验与原子 JSON 导出 | `CLI ledger` / `GET /api/ledger/verify` | `src/scuba_reg_ab/diver_ab_ledger/` | `tests/test_diver_ab_ledger.py` |
| `scuba_ab_probe` | Helmholtz 自由能 OOD 拒识与空组/全负样本安全评估 | `CLI uplift` / `POST /api/uplift/evaluate` | `src/scuba_reg_ab/scuba_ab_probe/` | `tests/test_scuba_ab_probe.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 跨层互斥规则同请求并发命中 | 若按输入顺序覆盖，结果随规则排列改变 | 依据 `(-priority, tie_breaker_key, rule_id)` 全序排序仲裁并输出冲突记录 | `src/scuba_reg_ab/diaphragm_ortho_matrix/service.py` | `tests/test_diaphragm_ortho_matrix.py::TestDiaphragmOrthoMatrix::test_order_invariant_arbitration` |
| 同层实验窗口时间边界或重叠 | 边界时刻漏分流或双实验并存 | 强制 UTC 半开区间 `[exp_start_utc, exp_end_utc)` 并先检重叠报错 | `src/scuba_reg_ab/diver_req_router/service.py` | `tests/test_diver_req_router.py::TestDiverReqRouter::test_overlap_window_rejected` |
| 并发发布/回滚陈旧版本覆盖 | 后到旧版本号请求覆盖已熔断配置 | SQLite `BEGIN IMMEDIATE` 事务内校验 `expected_version` 与条件更新 | `src/scuba_reg_ab/reg_exp_registry/service.py` | `tests/test_reg_exp_registry.py::TestRegExpRegistry::test_stale_version_rejected` |
| 大偏置 Logits 倾向性评分溢出 | 直接指数计算产生上溢或全零除零 | 采用最大值平移 LogSumExp/Softmax 并对照 60 位 Decimal 参考值 | `src/scuba_reg_ab/scuba_uplift_eval/service.py` | `tests/test_scuba_uplift_eval.py::TestScubaUpliftEval::test_extreme_logits_decimal_parity` |
| 气压传感器大常数基准与零方差批 | 平方均值差减发生灾难性抵消或除零异常 | Welford 单趟在线归约结合 `sqrt(var + eps)` 保护常数序列 | `src/scuba_reg_ab/crackp_srm_watchdog/service.py` | `tests/test_crackp_srm_watchdog.py::TestCrackpSrmWatchdog::test_welford_large_offset_and_zero_variance` |
| 空实验组或全负样本桶评测 | 精准率/召回率/PR-AUC 除零崩溃或虚高 | 显式区分 `EMPTY_ARM` 与 `ZERO_POSITIVES` 状态码并返回安全空指标 | `src/scuba_reg_ab/scuba_ab_probe/service.py` | `tests/test_scuba_ab_probe.py::TestScubaAbProbe::test_empty_arm_and_zero_positive_safety` |
| 分布外样本高置信放行 | 未校准 Logits 对噪声样本给高置信建议 | 温度缩放校准降低 ECE，并以 Helmholtz 自由能阈值触发 OOD 拒识 | `src/scuba_reg_ab/scuba_ab_probe/service.py` | `tests/test_scuba_ab_probe.py::TestScubaAbProbe::test_helmholtz_ood_rejection_and_calibration` |
| 实验版本变更后下游缓存陈旧复用 | 规则矩阵、熔断器或台账继续读取旧策略 | `reg_exp_registry` 变更 `config_hash` 后向三个下游服务广播缓存失效 | `src/scuba_reg_ab/reg_exp_registry/service.py` | `tests/test_reg_exp_registry.py::TestRegExpRegistry::test_config_hash_invalidation_broadcast` |

## 4. 核心一致性与工程不变式

- **版本单调与传播一致性**：`reg_exp_registry` 内所有实验发布、熔断与回滚操作都在 SQLite WAL `BEGIN IMMEDIATE` 事务中原子递进版本号并重算规范化 `config_hash`，提交后立即向 `diaphragm_ortho_matrix`、`freeflow_fault_breaker` 与 `diver_ab_ledger` 广播失效通知，避免陈旧缓存跨版本继续生效。
- **幂等与确定性重放**：给定相同的请求主键、盐值、实验窗口与 `config_hash`，`diver_req_router` 与 `diaphragm_ortho_matrix` 始终产出完全一致的槽位与裁决单；`diver_ab_ledger` 按顺序号串联 SHA-256 前置哈希，支持全链篡改检测与原子落盘导出。

## 5. 当前范围与运行边界

- 纯 Python 3.11 标准库离线自足运行，不依赖外部模型推理服务、第三方数学库或网络访问。
- 已知非目标范围：不包含硬件气压计串口采集驱动、多活跨机房分布式锁，以及多页浏览器前端控制台。
