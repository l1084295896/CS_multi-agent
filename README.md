# Python 实现 — LangGraph + FastAPI

基于 LangGraph StateGraph 的多 Agent 智能客服系统，专为金融/电商客服场景设计。4 个专业 Agent 协同工作，覆盖意图路由、知识检索、工单处理、合规审查全链路。

## 技术栈

| 组件 | 技术 |
|------|------|
| Agent 编排 | LangGraph StateGraph + MemorySaver |
| LLM | 阿里云 DashScope（Qwen-plus） |
| Embedding | DashScope text-embedding-v3 |
| HTTP 框架 | FastAPI + Uvicorn |
| 短期记忆 | Redis（可选，离线自动降级为内存存储） |
| 长期记忆 | FAISS IndexFlatIP（向量检索 + 磁盘持久化） |
| 可观测性 | OpenTelemetry（可选）+ AgentMetrics |
| 前端 | 单文件 HTML（零依赖） |

> **关于工作记忆：** LangGraph 内置的 `MemorySaver` 检查点机制承担了"工作记忆"的角色 — 在 Agent 间流转 `AgentState`（意图、中间结果、合规状态），并支持跨轮次状态持久化。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY（或设置系统环境变量）

# 运行测试
python -m pytest tests/ -v

# 启动服务
python -m api.main
```

服务启动后：
- **聊天界面**：http://localhost:8000/
- **API 文档**：http://localhost:8000/docs
- **系统指标**：http://localhost:8000/api/metrics

## 项目结构

```
python-impl/
├── agents/                       # Agent 实现
│   ├── supervisor.py             # Supervisor 编排（StateGraph 核心）
│   ├── intent_router.py          # 意图路由 Agent
│   ├── knowledge_rag.py          # RAG 知识检索 Agent
│   ├── ticket_handler.py         # 工单处理 Agent
│   └── compliance_checker.py     # 合规审查 Agent
├── memory/                       # 双层记忆系统
│   ├── short_term.py             # 短期记忆（Redis，30min TTL）
│   └── long_term.py              # 长期记忆（FAISS 向量库，持久化）
├── api/
│   └── main.py                   # FastAPI 入口 + DashScopeEmbeddings
├── tracing/
│   └── otel_config.py            # AgentMetrics + @trace_agent_call 装饰器
├── static/
│   └── index.html                # 聊天前端页面
├── tests/                        # 测试（57 个用例）
│   ├── conftest.py               # mock fixtures
│   ├── test_agents.py            # Agent 单元测试
│   ├── test_memory.py            # 记忆层测试
│   ├── test_supervisor.py        # 编排 + 路由测试
│   └── test_api.py               # API 端点测试
├── utils.py                      # @llm_retry 指数退避装饰器
├── TEST_CASES.md                 # 前端手动测试用例
├── requirements.txt
├── Dockerfile
├── .env.example
└── .gitignore
```

## Agent 架构

```
用户消息
    │
    ▼
┌──────────────┐
│ IntentRouter │  意图路由 — 分析用户意图，分发到合适的子 Agent
└──────┬───────┘
       │
  ┌────┼────┐
  ▼    ▼    ▼
┌────┐┌────┐┌──────────┐
│RAG ││工单││合规（直达）│
└──┬─┘└──┬─┘└────┬─────┘
   │     │        │
   └──┬──┘────────┘
      ▼
┌──────────────┐
│Compliance    │  合规审查 — 两阶段：规则引擎 + LLM 深度审查
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Supervisor   │  结果汇总 — 合并 Agent 输出，合规失败时自动创建升级工单
└──────────────┘
```

### Agent 详解

#### 1. IntentRouterAgent — 意图路由

**解决的问题：** 用户问题种类繁多（咨询、投诉、办理、账户），需要一个专业的分发器确保每条消息到达正确的处理 Agent。

- 多级意图分类：一级（咨询/投诉/交易/账户/合规）→ 二级（具体业务）
- 提取关键实体：产品名、订单号、金额等
- 输出路由建议：knowledge_rag / ticket_handler / compliance_checker
- 安全/欺诈类消息直接路由到 compliance_checker，跳过知识检索和工单处理
- 解析失败安全降级为 knowledge_rag

#### 2. KnowledgeRAGAgent — 知识检索

**解决的问题：** 客服知识库可能包含数百篇文档，需要从海量信息中精确检索并在回答中引用来源。

- 完整 RAG 管线：Query 改写 → FAISS 检索 (Top-5) → LLM 重排序 (Top-3) → 生成回答
- Query 改写将口语化问题转为检索友好的查询语句
- 回答严格基于文档，标注引用来源，金融产品自动附加风险提示
- 知识空缺时明确告知并建议转人工

#### 3. TicketHandlerAgent — 工单处理

**解决的问题：** 退款、理赔、开户等业务办理需要生成可追溯的工单，便于后续跟进和审计。

- 自动创建/查询工单，生成唯一工单号 `TK-YYYYMMDD-XXXXXX`
- 根据业务紧急程度自动判定优先级（urgent → high → medium → low）
- 支持 6 种工单类型：refund / claim / account_open / account_change / complaint / general
- 消息含工单号时正则匹配直接查询，省一次 LLM 调用且避免误判

#### 4. ComplianceCheckerAgent — 合规审查

**解决的问题：** 金融/电商行业有严格的合规要求，AI 回复不得包含违规承诺、不得泄露用户隐私。

- **两阶段审查：**
  - 规则引擎（毫秒级）：正则匹配 "保证收益"/"零风险" 等违规词 + PII 检测（手机号/身份证/银行卡/邮箱）
  - LLM 深度审查：处理越权承诺等规则无法覆盖的场景
- 高风险直接拦截，跳过 LLM 调用节省成本
- 检测到 PII 自动脱敏，合规失败自动创建升级工单
- 同时检查 Agent 输出和用户原始消息，确保 PII 不论路由到哪个 Agent 都能被捕获
- 跳过工单输出审查，避免"合规失败 → 创建工单 → 工单含违规原文 → 合规再失败"的死循环
- 支持直达路由：安全/欺诈类消息可由 IntentRouter 直接分发到合规审查，绕过 RAG 和工单

#### Supervisor — 编排与汇总

**解决的问题：** 多个 Agent 各自输出后，需要一个协调者合并结果、处理异常、确保合规。

- 通过 StateGraph 有向图连接 4 个 Agent，定义执行顺序
- 合规通过时合并各 Agent 输出生成最终回复
- 直达合规路径（如安全/欺诈举报）无 Agent 字符串输出时，由 LLM 生成上下文相关的回退响应
- 合规模块自动创建真实升级工单（TK- 编号），用户可凭工单号查询进度
- 支持 MemorySaver 检查点，可中断/恢复执行

## 关键设计决策

### LLM 重试

`@llm_retry(max_retries=2, base_delay=0.5)` — 所有 LLM 调用均使用指数退避重试装饰器，应对网络抖动和临时速率限制。只对瞬态错误重试，不浪费在解析失败上。

### 异步 Embedding

`DashScopeEmbeddings` 使用 `httpx.AsyncClient` 异步调用 DashScope 原生 Embedding API，不阻塞事件循环。

### 种子文档去重

服务首次启动时写入 3 篇种子文档（产品 FAQ、退款政策、开户流程），后续启动检测到 FAISS 索引已存在则跳过，避免重复写入。

### Redis 离线降级

Redis 不可用时自动降级为进程内存存储，30 秒冷却期内不重复尝试重连，避免连接风暴。

## API 接口

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 聊天前端页面 |
| `/api/chat` | POST | 主聊天接口 |
| `/api/history/{session_id}` | GET | 对话历史 |
| `/api/metrics` | GET | Agent 调用指标（次数/耗时/错误率） |
| `/health` | GET | 健康检查 |

### 测试

```bash
# 前端：打开 http://localhost:8000/，按 TEST_CASES.md 逐条测试
# 或直接调用 API：

curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_001", "message": "理财产品A的收益率是多少？"}'
```

## Docker

```bash
docker build -t smart-cs-python .
docker run -p 8000:8000 --env-file .env smart-cs-python
```
