# ChatRobot_v3

`ChatRobot_v3` 是一个面向企业知识问答场景的 RAG 应用，基于 FastAPI、PostgreSQL、SQLAlchemy、Celery、Redis，以及可切换的 FAISS / Milvus 向量后端构建。

当前已完成的核心能力：

- JWT 用户系统，支持注册、登录、`GET /api/v1/auth/me`
- 兼容 Swagger OAuth2 的登录流程
- collections / documents / conversations / messages 按用户隔离
- Celery + Redis 异步文档入库
- FAISS / Milvus 双向量后端切换
- `POST /api/v1/chat/completions` 支持普通 JSON 与 `stream=true` 的 SSE 流式输出
- 前端已支持登录、知识库管理、上传队列、文档状态、文档详情与分块预览、删除、重试入库和聊天

## 项目结构

```text
app/
  api/                FastAPI 路由
  core/               配置、安全、异常
  db/                 SQLAlchemy Base、Session、ORM 模型
  frontend/           HTML / CSS / JavaScript 前端
  rag/                loader、splitter、prompt
  repositories/       PostgreSQL 仓储层
  schemas/            Pydantic 模型
  services/           业务服务层
  vectorstores/       FAISS / Milvus 实现
  web/                Web 页面路由
  workers/            Celery app 与任务
alembic/              数据库迁移
data/                 原始文件、处理中间文件、FAISS 索引
scripts/              辅助脚本
tests/                测试
```

## 安装依赖

```powershell
pip install -r requirements.txt
```

## 环境变量

先复制环境变量模板：

```powershell
Copy-Item .env.example .env
```

重点变量如下：

```env
OBSERVABILITY_LOG_JSON=true
OBSERVABILITY_METRICS_ENABLED=true
OBSERVABILITY_TRACING_ENABLED=false
OBSERVABILITY_SERVICE_NAME=chatrobot-api
OBSERVABILITY_OTLP_ENDPOINT=http://localhost:4318/v1/traces

OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
RAG_EVAL_LLM_JUDGE_MODEL=

JWT_SECRET_KEY=replace-this-secret-key
JWT_ALGORITHM=HS256
JWT_ACCESS_TOKEN_EXPIRES_MINUTES=1440

DATABASE_URL=
DB_AUTO_INIT=true
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_USER=chatrobot
POSTGRES_PASSWORD=chatrobot
POSTGRES_DB=chatrobot

REDIS_URL=redis://localhost:6379/0
CELERY_BROKER_URL=
CELERY_RESULT_BACKEND=

RAG_CHUNK_SIZE=500
RAG_CHUNK_OVERLAP=80

VECTOR_BACKEND=faiss
MILVUS_URI=
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION=chatrobot_documents
```

说明：

- `DATABASE_URL` 优先级高于 `POSTGRES_*`
- `CELERY_BROKER_URL` 和 `CELERY_RESULT_BACKEND` 未设置时会回退到 `REDIS_URL`
- `RAG_CHUNK_SIZE` 和 `RAG_CHUNK_OVERLAP` 按 Python 字符数计算，不是模型 token 数；须保持 `0 <= RAG_CHUNK_OVERLAP < RAG_CHUNK_SIZE`
- `MILVUS_URI` 优先级高于 `MILVUS_HOST` / `MILVUS_PORT`
- `DB_AUTO_INIT=true` 时，应用启动仍会保留本地开发用的自动建表行为
- 生产环境建议设置 `DB_AUTO_INIT=false`，只通过 Alembic 管理数据库结构
- `OBSERVABILITY_METRICS_ENABLED=true` 时，应用会暴露 `GET /metrics` Prometheus 指标
- `OBSERVABILITY_TRACING_ENABLED=true` 时，需要同时安装 OpenTelemetry instrumentation 依赖并提供 OTLP endpoint

## Alembic 数据库迁移

项目现已接入 Alembic，用于统一管理数据库 schema。

执行最新迁移：

```powershell
alembic upgrade head
```

模型变更后生成新迁移：

```powershell
alembic revision --autogenerate -m "描述本次变更"
```

查看当前数据库版本：

```powershell
alembic current
```

查看迁移历史：

```powershell
alembic history
```

### 生产环境建议

建议按以下顺序部署：

1. 设置 `DB_AUTO_INIT=false`
2. 执行 `alembic upgrade head`
3. 启动 FastAPI
4. 启动 Celery Worker

### 现有数据库升级说明

首个迁移 `20260428_01` 同时支持：

- 全新空的 PostgreSQL 数据库初始化
- 旧版本数据库升级到当前 schema

它会补齐旧库缺失的 `owner_id` 字段，并把 collection 名称约束从旧的“全局唯一”升级为：

```text
(owner_id, name) 唯一
```

注意：

- 旧数据里的 collection / document / conversation 不会自动归属到新用户，缺失的 `owner_id` 仍需要你手工回填或重新导入
- 当前 bootstrap 迁移只实现了 `upgrade`，没有实现 `downgrade`

## 运行模式

| 模式 | API / Worker | PostgreSQL / Redis | 向量后端 | 访问地址 |
|------|--------------|--------------------|----------|----------|
| 本地开发 | 宿主机运行 | Docker | 默认 FAISS，可选 Milvus | `http://127.0.0.1:8000/` |
| 全 Docker 部署 | Docker | Docker | Milvus | `http://127.0.0.1:8080/` |

## 本地开发

本地开发默认使用 FAISS。确认 `.env` 包含：

```env
VECTOR_BACKEND=faiss
MILVUS_HOST=localhost
```

启动 PostgreSQL、Redis，执行迁移，然后分别启动 API 和 Worker：

```powershell
docker compose up -d postgres redis
alembic upgrade head
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

另开一个终端启动 Worker：

```powershell
celery -A app.workers.celery_app.celery_app worker --loglevel=INFO --pool=solo
```

如需在本地开发时使用 Milvus，将 `VECTOR_BACKEND` 改为 `milvus`，保持 `MILVUS_HOST=localhost`，并启动完整依赖：

```powershell
docker compose --profile milvus up -d postgres redis etcd minio milvus
```

## 全 Docker 部署（Milvus）

全 Docker 模式会运行 API、Worker、PostgreSQL、Redis、etcd、MinIO 和 Milvus。首次部署前复制并编辑 `.env`：

```powershell
Copy-Item .env.example .env
```

至少确认以下配置，并替换真实密钥：

```env
APP_ENV=prod
APP_DEBUG=false
DB_AUTO_INIT=false
VECTOR_BACKEND=milvus
DATABASE_URL=
MILVUS_URI=
OPENAI_API_KEY=your_api_key_here
JWT_SECRET_KEY=replace-with-a-strong-secret
```

`DATABASE_URL` 和 `MILVUS_URI` 留空时，Compose 会自动将容器内连接地址设置为 `postgres`、`redis` 和 `milvus`。不要在这两个变量中填写指向 `localhost` 的容器连接地址。

首次部署或升级时，按顺序执行：

```powershell
docker compose --profile milvus build
docker compose --profile milvus up -d postgres redis etcd minio milvus
docker compose --profile milvus run --rm api alembic upgrade head
docker compose --profile milvus up -d api worker
```

检查服务状态和关键日志：

```powershell
docker compose --profile milvus ps
docker compose --profile milvus logs --tail=100 api worker milvus
Invoke-RestMethod http://127.0.0.1:8080/api/v1/health
Test-NetConnection 127.0.0.1 -Port 19530
```

日常启动、跟踪日志和停止：

```powershell
docker compose --profile milvus up -d
docker compose --profile milvus logs -f api worker milvus
docker compose --profile milvus down
```

`down` 会停止并删除容器和网络，但保留命名卷中的 PostgreSQL、MinIO、etcd 与 Milvus 数据。使用 `VECTOR_BACKEND=milvus` 时，所有 Compose 启停命令都必须带 `--profile milvus`，否则 Milvus 依赖栈不会启动。

## 核心 API

公开接口：

- `GET /`
- `GET /api/v1/health`
- `POST /api/v1/auth/register`
- `POST /api/v1/auth/login`

受保护接口：

- `GET /api/v1/auth/me`
- `GET /api/v1/collections`
- `POST /api/v1/collections`
- `POST /api/v1/collections/{collection_id}/ingest`
- `POST /api/v1/documents/upload`
- `GET /api/v1/documents`
- `GET /api/v1/documents/{document_id}`
- `POST /api/v1/documents/{document_id}/retry`
- `DELETE /api/v1/documents/{document_id}`
- `POST /api/v1/chat/completions`

## 文档入库流程

1. 用户上传一个或多个文件
2. API 将原始文件保存到 `data/raw/`
3. API 在 PostgreSQL 中写入 document 元数据
4. API 投递 `ingest_document_task`
5. Celery Worker 执行加载、切分、embedding、写入向量库
6. 文档状态按以下流程推进：

```text
uploaded -> queued -> processing -> indexed
```

失败路径：

```text
uploaded/queued/processing -> failed
```

当前文档状态包括：

- `uploaded`
- `queued`
- `processing`
- `indexed`
- `failed`
- `deleted`

## 前端能力

首页 `GET /` 当前已支持：

- 登录页与独立注册页
- JWT 本地持久化与登录恢复
- 当前用户信息展示
- 知识库切换与创建
- 多文件上传队列反馈
- 文档状态自动轮询
- 单文档删除
- 单文档重试入库
- 文档详情与分块预览
- 会话历史列表与会话详情回放
- 会话历史独立滚动窗口
- 中断当前回答
- token 级流式聊天渲染
- 回答结束后的来源延迟回填

当前首页已统一为 `ChatRobot_v3 RAG 工作台`，采用“左侧知识库与文档中心 + 右侧知识问答”的双栏布局。左右主框架当前使用统一的较长高度；右侧回答正文区域占比更大，消息区固定在卡片内上下滚动；左侧会话历史也已支持独立滚动，避免会话过多时挤压布局。

## 向量后端切换

### FAISS

适合：

- 单机开发
- MVP
- 简单本地部署

```env
VECTOR_BACKEND=faiss
```

### Milvus

适合：

- 共享环境
- 更大规模文档量
- 更生产化的向量检索

```env
VECTOR_BACKEND=milvus
```

当前 Milvus chunk schema 包含：

- `id`
- `collection_id`
- `document_id`
- `chunk_id`
- `chunk_index`
- `text`
- `source_name`
- `source_path`
- `metadata_json`
- `embedding`
- `created_at`

## 重建向量索引

常用命令：

```powershell
python scripts/rebuild_vector_indexes.py --backend milvus
python scripts/rebuild_vector_indexes.py --backend milvus --collection-id <collection_id>
python scripts/rebuild_vector_indexes.py --backend milvus --document-id <document_id>
python scripts/rebuild_vector_indexes.py --backend faiss
```

切分器会依次优先使用段落、换行、中英文句末标点、分句标点、逗号和空格，最后按字符兜底；句末标点保留在前一个分块。修改切分配置或切分规则后，已有向量不会自动更新，必须为实际使用的 FAISS / Milvus 后端重建索引。建议先用 `--document-id` 对可恢复的测试文档试跑，再扩大范围；重建会先删除目标文档的旧索引。

## RAG 检索增强

当前版本已补充三层检索增强能力：

- `Hybrid Search`：同时执行向量召回与关键词召回，并使用 `RRF (Reciprocal Rank Fusion)` 融合结果
- `Reranking`：对融合后的候选分块按词覆盖率、短语命中、标题命中等信号进行二次重排
- `Query Rewriting`：针对多轮追问自动改写检索查询，将上下文相关的追问改写为更适合检索的独立问题

推荐将以下配置项加入 `.env`：

```env
RAG_USE_HYBRID_SEARCH=true
RAG_USE_RERANK=true
RAG_HYBRID_CANDIDATE_MULTIPLIER=3
RAG_HYBRID_RRF_K=60
RAG_KEYWORD_SCORE_THRESHOLD=0.2
RAG_QUERY_REWRITE_ENABLED=true
RAG_QUERY_REWRITE_HISTORY_MESSAGES=6
RAG_QUERY_REWRITE_MAX_CHARS=300
```

`POST /api/v1/chat/completions` 现在支持以下可选参数，用于按请求覆盖默认行为：

- `use_hybrid_search`
- `use_rerank`
- `use_query_rewrite`

## 宽召回与上下文预算

检索宽度与上下文宽度是两个独立旋钮：

- `RAG_TOP_K=20`：检索远多于 prompt 能容纳的候选。
- `RAG_CONTEXT_MAX_CHUNKS=12`：只让排名最前的 12 块进入回答上下文。
- `RAG_MAX_CONTEXT_CHARS=8000`：字符预算，作为第二道约束。

上下文按**整块**选取，装不下的整块丢弃而非从中间截断——半句残片不带任何标记，模型无法得知自己读到的是片段。同文档相邻块会裁掉 splitter 故意重复的 overlap，已被包含的重复内容直接跳过。裁剪只使用线上可得信号（排名、重复、预算），不使用任何评测标签。

在 DeepSeek 评测集（31 题，Milvus）上的实测取舍：

| | top_k=5 | top_k=20 / cap=12 | 变化 |
|---|---|---|---|
| evidence recall | 0.8387 | 0.9839 | +0.1452 |
| retrieval sufficiency | 0.7742 | 0.9677 | +0.1935 |
| groundedness | 0.4569 | 0.4791 | +0.0222 |
| 无依据陈述数 | 0.7097 | 0.6129 | −0.0968 |
| prompt tokens | 1056 | 2336 | **+121%** |

`cap=12` 是实测拐点：超过 12 块后 evidence 指标不再变化，只增加 token。上下文引用的 sources 只包含真正进入 prompt 的块——列出模型没看过的块会把答案错误归因给它。

## RAG 评估体系

当前项目已补充一套覆盖“检索质量 + 回答质量 + groundedness”的 RAG 评估体系，特点如下：

- 使用独立 JSON 数据集描述评估 case，不依赖前端或 HTTP 接口
- 支持 `collection_id`、`top_k`、`use_hybrid_search`、`use_rerank` 的数据集级和 case 级覆盖
- `top_k` 优先级为：命令行覆盖 → case → 数据集 `default_top_k` → 系统 `RAG_TOP_K`。
  数据集不写 `default_top_k` 时按当前部署宽度评测；写死会让报告描述一个没人实际运行的配置
- 支持 `relevant_evidence`、`relevant_chunk_ids`、`relevant_document_ids` 三种标注粒度
- 自动输出 `Precision@K`、`Recall@K`、`HitRate@K`、`MRR@K`、`MAP@K`、`NDCG@K`
- 主指标优先级为 evidence → chunk → document → source-only；只有来源标注时显示“不可测”而不是 `0`
- `relevant_evidence` 是与切分无关的稳定真值：标签绑定文档内容哈希 `document_key`、页码和引文，
  不绑定会随重新切分变化的 `chunk_id`；重新切分或更换 chunk_size 后无需重新标注
- evidence 标注额外输出 `evidence_recall_at_k`、`evidence_precision_at_k`、`evidence_mrr_at_k`、
  `evidence_ndcg_at_k`（0/1/2 分级）和 `retrieval_sufficiency`
- 支持 `candidate_answer` 直接评分，也支持基于当前 RAG 检索结果自动生成答案再评分
- 自动输出 `overall_answer_score`、`groundedness_score`、`grounded_sentence_ratio`、`query_term_coverage`
- 如果提供 `expected_answer_contains` 或 `reference_answer`，会额外计算答案覆盖率与参考答案相似度
- 支持可选 `LLM judge`，会和启发式答案分数并排输出，不替换已有指标

新增文件：

- `app/schemas/rag_eval.py`：评估数据集、case、检索/答案报告 schema
- `app/rag/evidence.py`：`document_key` 计算、引文规范化与与切分无关的证据匹配
- `app/services/rag_evaluation_service.py`：检索评估、答案评估、groundedness 评分与指标聚合
- `scripts/run_rag_evaluation.py`：命令行评估入口
- `data/evals/sample_retrieval_eval.json`：示例评估集模板

数据集示例：

```json
{
  "dataset_name": "sample-retrieval-eval",
  "default_collection_id": "your-collection-id",
  "_comment": "不写 default_top_k 即按部署的 RAG_TOP_K 评测；下面示例故意固定宽度",
  "default_top_k": 5,
  "default_use_hybrid_search": true,
  "default_use_rerank": true,
  "cases": [
    {
      "case_id": "leave-policy-annual-leave",
      "query": "员工年假制度是什么？",
      "relevant_evidence": [
        {
          "evidence_id": "annual-leave-days",
          "document_key": "sha256:...",
          "source_name": "employee-handbook.pdf",
          "page_start": 12,
          "page_end": 12,
          "section": "年假",
          "text": "人工选取的最小充分证据原文",
          "text_sha256": "sha256:...",
          "relevance_grade": 2
        }
      ],
      "relevant_chunk_ids": ["chunk-id-1"],
      "relevant_document_ids": ["document-id-1"],
      "reference_answer": "员工年假制度包含年假规则和审批流程。",
      "candidate_answer": "员工年假制度包含年假规则与审批流程。",
      "expected_answer_contains": ["年假", "审批流程"]
    }
  ]
}
```

`relevant_evidence` 字段约定：

- `page_start` / `page_end` 为 **1-based**（人工按渲染页码抄录）。loader 元数据是 0-based，
  转换只发生在 `app/rag/evidence.evidence_page_indices`，两套基准不会在其他地方混用。
- `document_key` 是源文件字节的 sha256，入库时由 `IngestionService` 写入每个 chunk 的元数据。
  在 `document_key` 之前入库的旧索引没有该键，此时匹配回退到 `source_name`，
  并在报告中以 `document_match_basis` 显式标记回退，不会当作强匹配。
- `relevance_grade` 只允许 `1`（部分相关）或 `2`（充分证据）。实际得分还取决于召回覆盖率：
  覆盖率不足时会从 2 降级为 1，因此 `retrieval_sufficiency` 不会被部分命中虚高。
- 证据匹配不复用检索/重排的关键词打分函数，避免"因共享词项被召回"与"支持答案"互相印证。

运行方式：

```powershell
python scripts/run_rag_evaluation.py --dataset data/evals/sample_retrieval_eval.json
python scripts/run_rag_evaluation.py --dataset data/evals/sample_retrieval_eval.json --answer-mode dataset
python scripts/run_rag_evaluation.py --dataset data/evals/sample_retrieval_eval.json --answer-mode generate
python scripts/run_rag_evaluation.py --dataset data/evals/sample_retrieval_eval.json --answer-mode dataset --llm-judge-mode auto
python scripts/run_rag_evaluation.py --dataset data/evals/sample_retrieval_eval.json --answer-mode generate --llm-judge-mode require
python scripts/run_rag_evaluation.py --dataset data/evals/sample_retrieval_eval.json --top-k 3
python scripts/run_rag_evaluation.py --dataset data/evals/sample_retrieval_eval.json --use-hybrid-search true --use-rerank true
python scripts/run_rag_evaluation.py --dataset data/evals/sample_retrieval_eval.json --output data/evals/reports/latest.json
```

输出说明：

- stdout 会打印完整 JSON 报告
- `summary.primary_metrics` 表示当前数据集的主指标均值
- `summary.chunk_metrics` / `summary.document_metrics` 会分别汇总不同标注粒度的结果
- `summary.answer_metrics` 会汇总答案质量和 groundedness 的均值
- `case_results[].answer_metrics` 会输出单条答案的 `overall_answer_score`、`groundedness_score`、`unsupported_statements`
- `--answer-mode dataset` 会直接评分数据集中的 `candidate_answer`
- `--answer-mode generate` 会基于当前检索结果自动生成答案后再评分，要求 `OPENAI_API_KEY` 可用
- `summary.llm_judge_metrics` 会汇总 LLM judge 的 `overall_score`、`groundedness_score`、`relevance_score`
- `case_results[].llm_judge_metrics` 会保留 LLM judge 的 strengths、weaknesses 和 rationale
- `--llm-judge-mode auto` 会在可用时执行 judge，不可用时跳过并写入 notes
- `--llm-judge-mode require` 会把 judge 视为强约束，失败时直接报错
- 诊断用 `RAG_EVAL_LLM_JUDGE_MODEL` 须与回答模型不同，未配置时 auto 跳过 Judge。
- `case_results` 会保留每个 query 的召回结果、答案、主指标和备注，便于排查失败 case

## 测试

主测试命令：

```powershell
python -m pytest tests\test_auth_api.py tests\test_health_api.py tests\test_web_page.py tests\test_vector_store_service.py tests\test_chat_api.py tests\test_document_api.py tests\test_collection_service.py
```

可选的 Milvus 集成测试：

```powershell
$env:TEST_MILVUS_ENABLED="1"
python -m pytest tests\test_milvus_integration.py
```

最近一次完整验证结果：

```powershell
node --check app\frontend\static\evaluations.js
node --check app\frontend\static\app.js
python -m compileall app scripts tests
python -m pytest
```

结果为：

- `66 passed, 1 skipped`

## Observability

- 所有 HTTP 响应都会回写 `X-Request-ID`，可用于前后端、Celery 和日志关联
- API 访问、错误异常、Celery 任务都会输出结构化 JSON 日志
- `GET /metrics` 暴露 HTTP 请求、延迟、异常和 Celery 任务指标
- OpenTelemetry tracing 默认关闭，开启后会对 FastAPI、SQLAlchemy、Celery 进行 tracing instrumentation

## 运维注意事项

- 上传成功只表示任务已进入队列，不代表向量入库已经完成
- 稳定使用聊天能力需要 PostgreSQL、Redis、Celery Worker 同时运行
- 当前 JWT 仍然只有 access token，尚未实现 refresh token 流程
- Alembic 已接入仓库，但如果本地环境还没安装依赖，需要先重新执行 `pip install -r requirements.txt`
## 评估报告看板

为了方便持续观察 RAG 基线变化，当前版本已经新增评估报告后端 API 和前端管理页。

后端接口：
- `GET /api/v1/evaluations/rag/datasets`
- `GET /api/v1/evaluations/rag/reports`
- `GET /api/v1/evaluations/rag/reports/{report_id}`
- `POST /api/v1/evaluations/rag/run`：返回 `202 Accepted` 和后台任务 ID
- `GET /api/v1/evaluations/rag/runs/{task_id}`：查询完成数、总数、状态和最终报告

前端入口：
- `GET /evaluations`
- 首页已经增加“评估看板”入口

当前能力：
- 可直接读取 `data/evals/` 下的数据集
- 通过 Celery Worker 在后台运行评估，并按逐 case 进度显示“已完成 X/总数”
- 可把结果持久化到 `data/evals/reports/`，历史报告按 `created_at` 倒序展示
- 可查看历史报告摘要、完整 summary 和逐 case 结果
- 可在页面里切换 `answer_mode` 与 `llm_judge_mode`
- 可覆盖 `collection_id`、`top_k`、`use_hybrid_search`、`use_rerank`

API 调用示例：

```powershell
$run = Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/v1/evaluations/rag/run `
  -Headers @{ Authorization = "Bearer <access_token>" } `
  -ContentType "application/json" `
  -Body '{
    "dataset_path": "sample_retrieval_eval.json",
    "answer_mode": "dataset",
    "llm_judge_mode": "off",
    "persist": true
  }'

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/api/v1/evaluations/rag/runs/$($run.task_id)" `
  -Headers @{ Authorization = "Bearer <access_token>" }
```

评估不再占用 API 请求线程，但必须保持 Redis 和 Celery Worker 运行。任务进度存储在 Celery 结果后端；如果设置 `CELERY_TASK_IGNORE_RESULT=true`，进度查询将不可用。

## RAG 发布验收

本轮单人标注，未评估标注者间一致性。主集 31 题均可答，拒答集另有 6 题不可答、6 题可答。主集的 `abstention_accuracy` 仅反映是否误拒可答题。独立拒答集须 12/12 有输出并计分，单列版本、分母、正确拒答、误拒、幻答、无输出。本轮没有为拒答集建立独立回归基线，不跨集合比较准确率。

Judge 默认关闭，实际模型、评分和耗时均为空。诊断时单独记录实际模型。2026-08-25 v2 完整校准 10/15 一致（66.7%，未通过），详见 `judge_calibration_deepseek_v2_complete_20260825.json`。保留校准标准，Judge 分数与时间均不参与放行。规则评分可复算，模型生成有波动。

| 验收项 | 通过条件 |
| --- | --- |
| 建立基线 | 同一干净提交、Worker 源码指纹、数据集版本与哈希、索引和配置。每轮 31/31，有效任务、报告均独立，召回顺序与分数一致。首三轮检索 P95 样本 σ 小于 100 ms 时补足五轮。 |
| 独立候选未回归 | 证据召回、充分性、nDCG、事实完整性、陈述正确性、groundedness、回答或拒答决策准确率下降均不超过 0.02，错误来源率上升不超过 0.02。证据精度仅观察。检索和回答 P95 各自回退不超过基线 2σ。缺证、不可比、不可测、回归均阻止发布。 |
| 提速已证明 | 独立保留原提速硬条件。与同口径优化前重复基线比较，检索 P95 均值改善须超过 2σ，按原冻结目标同时核对 20% 下限，且质量不过线。缺少对照时发布验收仍未完成。 |

回答耗时直接读取 `p95_answer_total_ms`，包括检索、上下文组装和生成，不代表流式首字或 HTTP 全链路耗时。报告保留逐轮值、均值、样本 σ 和有效数。质量 σ 大于 0.02 时调查并记录原因，不调宽阈值。单次报告看板仅辅助对比。

### 本地签名预检

在仓库根目录使用 Python 3.11。PowerShell 7 可先列出 PATH 中各版本，再测试实际能力。

```powershell
Get-Command openssl -All | ForEach-Object { $_.Source; & $_.Source version }
python scripts/release_attestation.py preflight
if ($LASTEXITCODE) { throw '缺少可用的 OpenSSL，停止验收' }
python -m pytest tests/test_release_ci.py -q
```

签名、验签和测试均按 PATH 内绝对目录的顺序，选用首个能生成 P-256 密钥、导出公钥、完成 SHA-256 签名并拒绝被篡改消息的可执行文件。仅使用可信安装目录。预检在临时目录中使用一次性密钥，不读取发布私钥，不修改 PATH。旧版本可能对未知命令返回成功却不生成文件。若均不通过，在当前终端将可用安装的目录置前再预检，不跳过签名测试。

### 离线检索差异诊断

已有至少三轮元数据时，在下文定义的 `$inputs` 和 `$batch` 上运行。无需 Worker、Redis、向量库或模型。仅使用本机题集、报告及配置。

```powershell
$diagnosis = Join-Path $batch ("diff-" + [guid]::NewGuid().ToString() + ".json")
python scripts/freeze_rag_baseline.py analyze @inputs --diagnostics $diagnosis
$status = $LASTEXITCODE
if (Test-Path -LiteralPath $diagnosis) { Get-Content -Raw -LiteralPath $diagnosis }
if ($status) { throw '一致性或输入校验失败，禁止冻结' }
```

先核对报告、数据版本、摘要及独立任务。比较失败仍写入新诊断文件并返回非零，输入无效时不生成诊断。该文件不包含原问题、块正文、回答、向量或凭据。题和块以 ID 的 SHA-256 前 16 位标识，仍按本地资料保管。轮次从 1 开始，按参数顺序编号。各对按题和块 ID 对齐，区分集合变化、同集合换位和同块分数变化，跨对按题去重。仅向量分数发生变化的块纳入计数。缺少序号等信息时上下文标为 `unknown`，不能据前若干名推断实际输入。

`dense_rank_replay` 在向量名次或最终分数变化的同块上固定左轮文本和关键词名次，用当前配置的 RRF 常数和原重排函数检验两轮分数。该常数未记入旧报告，复算结果只能解释差异传播。全部 Top-K 顺序和分数仍执行原始严格比较。诊断不能替代基线、拒答报告或提速证据。

可选传入 `--context-index <本地 JSON 文件>`。在只读快照中依次核对文档 ID、块 ID、来源名和正文，使用 `scripts.retrieval_diagnostics.context_key` 计算键，以快照中真实的非负块序号为值。核验后仅保留这份映射，勿提交或公开。缺项保持不可测。上下文按项目的去重、相邻重叠裁剪、块数和字符预算重建，比较实际入选 ID 序列与上下文文本，不推断完整提示词或生成结果相同。

### 固定向量实验边界

`scripts.embedding_replay.experiment` 仅供单独授权的诊断使用，无自动外发入口。传入四个互异题目的 ID 与原文映射、单次嵌入函数、只读 Milvus 后端、设置、逻辑集合及维度。调用方须事先核验题集哈希、授权范围、端点、集合快照和参数，并在请求前登记预算。每题三次，禁用重试与重定向，失败即停。每个向量在内存中经原检索服务回放五次，记录候选摘要、次序、分数、边界分差、余弦距离和最大坐标差。比较前后快照。固定向量回放不得计入真实延迟或替代正式运行。合成测试可离线运行 `python -m pytest tests/test_embedding_replay.py -q`。

### 环境与费用

从项目根目录使用 Python 3.11 与 PowerShell 7。`OPENAI_BASE_URL` 填 SDK 基址，通常以 `/v1` 结尾。`DATA_DIR`、`EVAL_DATA_DIR`、`EVAL_REPORT_DIR` 的相对路径锚定项目根，默认依次为 `data`、其下 `evals` 和 `reports`。宿主与容器须挂载同一份数据。镜像仅包含运行文件、迁移、测试和验收脚本。配置通过 `env_file` 注入。

```powershell
python -m pytest tests -q -rs
$env:RAG_CODE_COMMIT = git rev-parse HEAD
docker compose --profile milvus up -d postgres redis etcd minio milvus
docker compose build api worker
python scripts/freeze_rag_baseline.py check-broker
if ($LASTEXITCODE) { throw '存在旧任务或无法验证队列，禁止启动 Worker' }
docker compose run --rm --no-deps worker python scripts/freeze_rag_baseline.py check-broker
if ($LASTEXITCODE) { throw '容器队列未就绪' }
docker compose --profile milvus up -d api worker
docker compose exec -T worker python -c "from app.rag.run_identity import worker_commit,workspace_fingerprint; print(worker_commit(),workspace_fingerprint())"
python -c "from app.rag.run_identity import workspace_fingerprint; print(workspace_fingerprint())"
docker compose exec -T -e TEST_MILVUS_ENABLED=1 -e TEST_MILVUS_HOST=milvus worker python -m pytest tests/test_milvus_integration.py -q
```

**启动 Worker 前必须隔离旧消息。** Redis 列表为空仍可能有未确认消息，消费者会自动恢复并触发模型费用。先停用其他投递端，宿主、API、Worker 使用同一个专用 Redis broker 库及独立结果库。在启动前分别核对宿主与 Compose 容器的配置，运行 `check-broker`。存在待办或未确认消息时保留原库，选择空库，勿清队列或恢复旧 Worker。带构建提交的发布镜像通过 Compose 启动时会自动复查，存在待办或未确认消息时拒绝启动消费者。普通开发镜像保留消费积压文档的行为。检查是瞬时快照，不能取代独占队列。若使用本地独立服务名，下列命令中的 worker 替换为实际名称。

核对两个指纹、提交、Redis 结果后端和 `CELERY_TASK_IGNORE_RESULT=false`。本轮固定 Milvus、4096 维 `qwen3-embedding-8b`、Top-K 20、上下文最多 12 块。现场确认逻辑集合包含 308 个唯一块、三份文档及强 `document_key`。不符时停止，勿自动重建。登录 `/evaluations` 检查提交、进度、打开和比较。

**下列步骤需先批准外发问题和召回文本及模型预算。** 先在 Worker 用 `python scripts/check_embedding_collection.py` 验证端点，再以一题测试生成。三轮基线加独立候选为 124 主集题次，拒答另计 12 题次。补到五轮时共 198 题次，另计探测、样本和重试。每轮完成后复核再投下一轮。超时只停止等待，按任务 ID 确认后台状态，禁止重投补位。

```powershell
$collection = Read-Host '输入现场核验的逻辑集合 ID'
$batch = Join-Path tmp ([guid]::NewGuid().ToString())
$main = 'deepseek_academic_prompts_eval.json'
function Invoke-EvaluationRound([string]$label, [string]$dataset) {
    python scripts/freeze_rag_baseline.py run --dataset $dataset --collection-id $collection --code-commit $env:RAG_CODE_COMMIT --run-label $label --metadata-output (Join-Path $batch "$label.json") --timeout 1800
    if ($LASTEXITCODE) { throw "评测失败，停止后续投递" }
}
Invoke-EvaluationRound r1 $main
Invoke-EvaluationRound r2 $main
Invoke-EvaluationRound r3 $main
$inputs = @('--metadata', "$batch/r1.json", '--metadata', "$batch/r2.json", '--metadata', "$batch/r3.json")
python scripts/freeze_rag_baseline.py analyze @inputs
```

若 `extend_to_five_runs` 为真，另跑 `r4` 和 `r5`，执行 `$inputs += @('--metadata', "$batch/r4.json", '--metadata', "$batch/r5.json")` 后重新分析。确认检索确定性与波动后写新文件，旧材料保持原样。

```powershell
$baseline = Join-Path $batch 'baseline.json'
python scripts/freeze_rag_baseline.py freeze @inputs --output $baseline
if ($LASTEXITCODE) { throw '基线冻结失败' }
Invoke-EvaluationRound candidate $main
Invoke-EvaluationRound refusal 'deepseek_refusal_eval.json'
function Get-EvaluationReport([string]$label) {
    $id = (Get-Content -Raw "$batch/$label.json" | ConvertFrom-Json).report_id
    $dir = python -c "from app.core.config import get_settings; print(get_settings().eval_report_dir)"
    Join-Path $dir "$id.json"
}
$candidate = Get-EvaluationReport candidate
$refusal = Get-EvaluationReport refusal
python scripts/check_release_gate.py --baseline $baseline --candidate $candidate --json
if ($LASTEXITCODE) { throw '候选未通过回归门禁' }
```

### GitHub Actions 信任边界

`offline.yml` 在托管 runner 做 Python 3.11 依赖检查、离线回归、前端契约与合成闭环。稀疏检出排除数据目录，私有 PDF、标签和历史报告相关测试须在可信本机补跑。历史提交已有数据文件，公开仓库前须另做历史审查，稀疏检出不能清除 Git 历史。

真实报告留在可信本机。签名者需审核数据来源、索引一致性、波动解释、页面与本地测试结果。准备仓库外的 OpenSSL 签名私钥及对应 PEM 公钥。`$reference` 为同口径优化前祖先提交生成的独立新格式基线，旧阶段 2 基线不适用。以下签名命令复用 CLI 的完整判定，并额外核验拒答集、源码和提速对照。

```powershell
python scripts/release_attestation.py sign --baseline $baseline --candidate $candidate --refusal $refusal --reference $reference --private-key $privateKey
```

仅把输出的 `evidence` 和 `signature` 交给 `Release acceptance` 手动工作流。仓库管理员需限制 `release` 环境和分支、保护工作流文件，设置环境变量 `RAG_RELEASE_PUBLIC_KEY` 为 PEM 公钥，将离线测试和当前 SHA 的 `acceptance` 成功设为合并及发布所需检查。缺少有效签名、受保护引用、离线通过记录或匹配 SHA 均阻断。签名证明受信持钥者对摘要背书，不能独立证明私有输入的真实性。工作流不自动发布。

## 本地 Qwen3 Embedding 选型与双轨评测

默认 EMBEDDING_PROVIDER=cloud，原云端 Embedding 与聊天配置继续生效。切换应用时仅在独立进程中同时设置 EMBEDDING_PROVIDER=local、VECTOR_BACKEND=milvus、MILVUS_COLLECTION=chatrobot_documents_qwen3_local_1024 和 LOCAL_EMBEDDING_BASE_URL。不要覆盖原 .env。EmbeddingService 显式选路，聊天依然走原独立配置。仅做离线实验时使用下方专用命令，它们会在进程内选择无密钥的本地客户端，构建脚本仍需从原配置读取云端集合名。

宿主机单进程持有模型，API 与 Worker 可共享同一实例。相较于进程内 Sentence Transformers，避免在各进程复制模型，也无需将 CUDA 依赖放进应用镜像。服务绑定 127.0.0.1，宿主客户端默认 http://127.0.0.1:8876，受信 Docker Desktop 网络可先检查 http://host.docker.internal:8876/health 再配置对应地址。无鉴权，仅限可信本机和受控容器，禁止公网映射。容器不通时用宿主实验命令，勿扩大监听。客户端禁代理、跳转和云端回退。健康检查返回模型、版本、设备、加载时间和计数。LOCAL_UNAVAILABLE、MODEL_LOAD_FAILED、CUDA_UNAVAILABLE、LOCAL_OOM、LOCAL_TIMEOUT 和 LOCAL_IDENTITY 分别表示连接、加载、CUDA、内存、超时和模型身份问题。

### 单独安装与下载

以下 PowerShell 7 命令从仓库根运行，使用 Python 3.11，主应用需已具备 requirements.txt 依赖和可访问的本机 Milvus。确认 python 来源。新环境安装示例如下，若目录已存在请复核后复用。GPU 包只在专用环境中安装，普通 pytest 和 Actions 不执行下载或 GPU 实验。

```powershell
Get-Command python
if (Test-Path tmp/qwen-env) { throw '请先检查已有环境' }
python -m venv tmp/qwen-env
$qpy = (Resolve-Path tmp/qwen-env/Scripts/python.exe).Path
& $qpy -m pip --isolated install --index-url https://download.pytorch.org/whl/cu118 torch==2.3.0+cu118 torchvision==0.18.0+cu118
& $qpy -m pip --isolated install --index-url https://pypi.org/simple -r requirements-local-embedding.txt
```

仅下载 [Qwen 官方固定 revision](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) 的四个文件。启动会校验全部 SHA-256，已有文件校验失败时先排查来源，禁止绕过校验。

```powershell
$rev='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
$cache=Join-Path 'tmp/qwen' $rev
New-Item -ItemType Directory -Force $cache | Out-Null
foreach ($name in 'config.json','tokenizer_config.json','tokenizer.json','model.safetensors') {
    $path=Join-Path $cache $name
    if (Test-Path -LiteralPath $path) { continue }
    if (Test-Path -LiteralPath "$path.part") { throw "请检查未完成文件 $name" }
    curl.exe --fail --show-error -L --proto '=https' --output "$path.part" "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/$rev/$name"
    if ($LASTEXITCODE) { throw "下载失败 $name" }
    Move-Item -LiteralPath "$path.part" -Destination $path
}
```

### 离线运行

窗口一启动单实例。服务忽略 .env，按进程环境变量和 .env.example 所示默认值加载。使用 CUDA FP16、eager attention、eval 和 inference_mode，禁用 KV 缓存。左填充，8192 tokens 右截断，取最后非填充 token，转 float32 并 L2 归一化，输出 1024 维。文档输入原文。查询按官方格式添加下述两行前缀，紧接问题。

```text
Instruct: Given a web search query, retrieve relevant passages that answer the query
Query:
```

```powershell
$env:HF_HUB_OFFLINE='1'
$env:HF_HUB_DISABLE_TELEMETRY='1'
& ./tmp/qwen-env/Scripts/python.exe -m scripts.local_embedding_server
```

窗口二保持原 cloud 配置，传入逻辑集合 ID。仅适用于三份文档分别 75、86、147 块的当前评测语料。查询和文档 batch 均固定 1。创建脚本先读 4096 维源集合，内存编码后一次插入独立集合，强一致回读，比较逐块内容、元数据和向量摘要。已有目标只核验，发现中断留下的部分集合或身份冲突立即停止并保留现场。不要并发运行建库或导入任务。核对已有可信清单中的 local.digest，内容或向量变化需重新调查。不要提交 tmp、模型、数据、报告或凭据。

```powershell
$env:LANGCHAIN_TRACING_V2='false'
$env:LANGSMITH_TRACING='false'
$logical=Read-Host '逻辑集合 ID'
$dir=Join-Path tmp ([guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $dir | Out-Null
$manifest=Join-Path $dir 'collection.json'
Invoke-RestMethod http://127.0.0.1:8876/health
python -m scripts.local_collection --collection-id $logical --output $manifest
if ($LASTEXITCODE) { throw '核验失败' }
python -m scripts.local_track cold --manifest $manifest --directory $dir
python -m scripts.local_track repeat --manifest $manifest --directory $dir
# 仅在窗口一 Ctrl+C 停止本轮服务并重新启动，确认新 PID 和 calls=0 后继续
Invoke-RestMethod http://127.0.0.1:8876/health
python -m scripts.local_track cold --manifest $manifest --directory $dir
python -m scripts.local_track main --manifest $manifest --directory $dir
python -m scripts.local_collection --collection-id $logical --output (Join-Path $dir 'verification.json')
```

每步检查退出状态，保留所有失败报告。轨道 A 使用原检索器、上下文构建器与评测器。cold 对比两次进程的逐题 vector_sha256，repeat 逐题 10 次实时编码，每个向量在内存回放 5 次，逐阶段对照 members、order、scores 与 context 摘要。main 三轮均实时推理，末尾输出差异，空字典表示记录阶段完全一致。按排序键的 JSON 对去掉 sha256 后的报告调用 app.rag.run_identity.report_digest 复核。固定回放不计时，检索计时不含单列的上下文构造。retrieval_only 不生成答案，禁止用于签名验收、冻结和正式提速结论。

轨道 B 继续遵循 proces.md 和原发布流程，使用 end_to_end、generate 和 Judge off。仅在获授权后独立运行。若选本地模型，所有发布进程须使用一致的端点身份及 EMBEDDING_INDEX_SHA256（经核验的 local.digest），Worker 在推理前后核验快照。端点、向量空间、推理配置或索引摘要变化均需重新评估可比性。缺少新增身份的历史报告只用于 analyze。模型选型参考值不进入门禁。
