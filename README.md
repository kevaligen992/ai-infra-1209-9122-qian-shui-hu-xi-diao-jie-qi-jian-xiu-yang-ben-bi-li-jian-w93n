> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# scuba_reg_ab — 潜水呼吸调节器技师推荐正交实验分流与漏气熔断引擎

纯 Python 3.11 标准库实现的潜水呼吸调节器保养技师推荐正交 A/B 实验分流、采样比偏差与压漂监控、中压漏气自动熔断回切与离线评估验证引擎。

## 业务对象与核心能力

- **业务对象**：潜店装备主管发起的潜水呼吸调节器保养技师推荐请求（DIN 一级头隔膜拆检、Yoke 一级头高压座密封检测、平衡式二级头开启压标定），以及正交实验层与漏气返修护栏策略。
- **核心产出**：确定性正交分流裁决单（含盐值分桶槽位、优先级仲裁与版本配置哈希）与中压漏气/自由流返修飙升自动熔断回切凭证（含防篡改哈希链台账）。
- **零第三方依赖**：100% 使用 Python 3.11 标准库（`http.server`、`sqlite3` WAL、`hashlib`、`decimal`、`dataclasses`、`argparse`、`unittest`），兼容 Apple Silicon (`linux/arm64`) 与 `linux/amd64`。

## 模块结构

- `src/scuba_reg_ab/diver_req_router/`：SHA-256 盐值分桶（`0..9999` 槽位）与 UTC 半开区间 `[exp_start_utc, exp_end_utc)` 生效窗口及重叠校验。
- `src/scuba_reg_ab/diaphragm_ortho_matrix/`：正交实验层分配与跨层互斥优先级仲裁，按 `config_hash` 缓存。
- `src/scuba_reg_ab/crackp_srm_watchdog/`：卡方 SRM 采样比偏差检验与 Welford 单趟方差监控（中压蠕变与开启压漂移）。
- `src/scuba_reg_ab/freeflow_fault_breaker/`：自由流/中压漏气返修护栏熔断器，触发后自动回切控制组并随 `config_hash` 失效缓存。
- `src/scuba_reg_ab/scuba_uplift_eval/`：数值稳定平移 LogSumExp/Softmax 倾向性评分与 CUPED 方差缩减增益估计。
- `src/scuba_reg_ab/reg_exp_registry/`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁（`expected_version`）的实验发布/熔断/回滚注册表，并向相关模块广播 `config_hash` 失效。
- `src/scuba_reg_ab/diver_ab_ledger/`：SHA-256 哈希链审计台账、篡改检测与原子 JSON 导出。
- `src/scuba_reg_ab/scuba_ab_probe/`：Helmholtz 自由能 OOD 拒识、温度缩放校准及空组/全负样本安全评估。

## 快速运行

### 运行全套单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行 CLI 演示与子命令

```bash
# 完整端到端演示
PYTHONPATH=src python3 -m scuba_reg_ab.cli demo --db-path /tmp/scuba_reg_ab.sqlite

# 单批请求正交分流
PYTHONPATH=src python3 -m scuba_reg_ab.cli dispatch --input sample_data/reg_dispatch_requests.json

# 护栏熔断检查
PYTHONPATH=src python3 -m scuba_reg_ab.cli guardrail --input sample_data/freeflow_dirty_breaker.json

# 离线 OOD 与 CUPED 评估
PYTHONPATH=src python3 -m scuba_reg_ab.cli uplift --input sample_data/scuba_ab_eval.json
```

### 启动 HTTP JSON 服务

```bash
PYTHONPATH=src python3 -m scuba_reg_ab.server --host 0.0.0.0 --port 8000
```

健康检查与路由清单：

```bash
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/routes
```

### Docker Compose 启动

```bash
docker compose up --build -d
curl http://127.0.0.1:22122/healthz
docker compose down --remove-orphans
```
