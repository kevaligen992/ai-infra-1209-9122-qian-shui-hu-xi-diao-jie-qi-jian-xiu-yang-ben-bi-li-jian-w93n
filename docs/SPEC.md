# scuba_reg_ab 数据契约与数值规格说明

## 1. 核心数据契约

### 1.1 分流请求 (`DiverDispatchRequest`)
- `request_id: str` — 请求唯一流水号（非空）
- `shop_id: str` — 潜店标识（非空）
- `supervisor_id: str` — 装备主管工号
- `regulator_brand: str` — 调节器品牌（如 `Apeks` / `Scubapro` / `Atomic` / `AquaLung`）
- `stage_type: str` — 保养部件类型（`din_first_stage` / `yoke_first_stage` / `balanced_second_stage`）
- `requested_at_utc: str` — ISO-8601 UTC 或带偏移时间戳（统一转换至 UTC 后匹配半开窗口）
- `urgency_tier: str` — 工单紧急度（`standard` / `expedite` / `expedite_liveaboard`）
- `features: dict[str, float]` — 技师推荐特征摘要（历史首检通过率、同品牌熟练度、工位负载等）

### 1.2 实验窗口 (`ExperimentWindow`)
- `exp_id: str`、`layer_id: str`、`salt: str`
- `exp_start_utc: str`、`exp_end_utc: str` — 严格半开区间 `[exp_start_utc, exp_end_utc)`，满足 `start < end`
- `traffic_ranges: tuple[tuple[int, int], ...]` — `0..10000` 槽位半开区间集合
- `arm_allocations: dict[str, int]` — 组别槽位宽度分配（非负整数，总和等于覆盖槽位数）
- `priority: int`、`version: int`

### 1.3 台账链 (`LedgerEntry`)
- `seq_no: int` — 单调递增序号（从 `1` 开始）
- `prev_hash: str` — 上一条记录的 64 位小写十六进制 SHA-256 摘要（首条为 64 个 `"0"`）
- `entry_hash: str` — `SHA256(f"{seq_no}|{event_type}|{exp_id}|{config_hash}|{prev_hash}|{canonical_payload}")`

## 2. 数学公式与数值容限

1. **SHA-256 盐值分桶**：
   $$\text{slot}(k, s) = \text{int.from\_bytes}(\text{SHA256}(\text{utf8}(s + \text{":"} + k))[:8], \text{"big"}) \bmod 10000$$
2. **平移 LogSumExp 与 Softmax**：
   $$m = \max_i (z_i / T), \quad \text{LSE}(z/T) = m + \ln \sum_i \exp(z_i / T - m), \quad p_i = \exp(z_i / T - \text{LSE}(z/T))$$
   相对 60 位精度 `Decimal` 参考实现，在极端输入 $z_i \in [-500, +500]$ 下最大绝对误差要求 `< 1e-6`。
3. **卡方 SRM 检验**：
   $$\chi^2 = \sum_{i=1}^k \frac{(O_i - E_i)^2}{E_i}, \quad E_i = N \cdot r_i$$
   通过正则化上不完全伽马函数 $Q(\text{df}/2, \chi^2/2)$ 计算双侧尾部近似 $p$ 值，当 $p < p_{\text{threshold}}$ 时发出样本比告警。
4. **Welford 单趟在线方差与标准化**：
   $$\delta = x_n - \mu_{n-1}, \quad \mu_n = \mu_{n-1} + \frac{\delta}{n}, \quad M_{2,n} = M_{2,n-1} + \delta (x_n - \mu_n)$$
   样本方差 $s^2 = \max(0.0, M_{2,n} / (n - 1))$，标准化分母 $\sqrt{s^2 + \epsilon}$ ($\epsilon = 10^{-12}$)，保证大常数基准（如 $10^5$）与常数序列（零方差）下结果有限且无除零异常。
5. **CUPED 方差缩减增益**：
   $$\theta = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}, \quad Y_{\text{cuped}} = Y - \theta (X - \bar{X})$$
   当 $\text{Var}(X) = 0$ 时安全退化为 $\theta = 0$。
6. **Helmholtz 自由能 OOD 拒识**：
   $$E(x; T) = -T \cdot \text{LogSumExp}(x / T)$$
   当样本自由能 $E(x; T)$ 高于标定拒识门限时判定为 `REJECT_OOD`；同时支持温度缩放最小化 NLL 以降低 ECE（期望校准误差）。

## 3. 退化样本与状态码表

| 状态/原因码 | 触发条件 | 处理动作 |
|---|---|---|
| `WINDOW_OVERLAP_REJECTED` | 同层同槽位区间存在时间交集 | 拒绝注册并列出冲突窗口对 |
| `OUT_OF_WINDOW_FALLBACK` | 请求时刻不在任何有效 `[start, end)` 内 | 退回默认控制组策略 |
| `ARBITRATION_SUPPRESSED` | 多条互斥规则同时命中 | 按最高优先级保留胜出规则并记录被抑制规则 |
| `BREAKER_TRIPPED_ROLLBACK` | 自由流/中压漏气率超阈值或 SRM 严重失衡 | 自动熔断并将实验回切至控制组 |
| `STALE_VERSION_CONFLICT` | 提交的 `expected_version` 落后于当前版本 | 拒绝更新并保持数据库原子状态不变 |
| `EMPTY_ARM` | 分桶样本数为 0 | 返回空指标与状态码，避免除零 |
| `ZERO_POSITIVES` | 桶内真实正样本数为 0 | 置 `recall=None` / `pr_auc=None` 并提示全负桶 |
| `OOD_FREE_ENERGY_EXCEEDED` | Helmholtz 自由能超过拒识阈值 | 触发 `REJECT_OOD` 拦截放行 |
| `LEDGER_TAMPER_DETECTED` | 台账前置哈希或记录摘要校验失败 | 返回损坏序号列表并阻止签发合规凭证 |
