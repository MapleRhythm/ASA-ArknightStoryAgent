# 前提识别与人物关系复核候选（2026-11-15）

这是独立候选，不改变现有发布默认。新增 `NarrativeAgent` 可调用远端 API，
也可连接本地 3bit 27B 的 OpenAI 兼容服务。检索使用已有 BM25/dense 索引，
在 CPU 上执行，不加载 MiniRAG 或 reranker。

模型自行识别前提与角色关系，按缺失信息请求补检索，证据充分即停止。
回答前另一次模型调用审查角色、时间和引用；最终文字直接取自复核后的事实，
避免渲染阶段再编造。代码只验证格式、稳定证据 ID 与原文引文，不用人物词表
决定语义，不设置事实数量上限，不把引文匹配当成语义蕴含证明。

检索和上下文有明确预算。证据超限会报错，不截断后冒充完整原文；结构或引文
两次不合法也会报错，不计作成功拒答。模型复核仍可能误判，不能代替人工金标。

首轮实现、开发集和新家族预试的全部结果（包括失败与退步）见 `RESULTS.md`。
后续 A100 共享推理、27B 服务桥接和通用复核对照见 `A100_FOLLOWUP.md`。
GLM-5.3 与 CPU 检索已有端到端记录，27B 原生服务已有固定证据验证，
27B 完整检索与前端链路仍待实测。

2026-11-23 的主体错配文献调研与 20 题同预算对照见
`../binding_evidence_20261123/README.md`。

## 运行 API 和简易前端

设置 `ASA_MODEL_ENDPOINT`、`ASA_MODEL_NAME` 和 `ASA_MODEL_API_KEY`，密钥只放在
服务端环境变量。`ASA_MODEL_ENDPOINT` 是完整的 `/chat/completions` URL。

```bash
python scripts/run_narrative_agent.py \
  --index-dir /path/to/indexes/arknights_story \
  --embedding-model /path/to/model/embeddings
```

浏览器打开 `http://127.0.0.1:8765`，接口为 `POST /api/ask`，请求：

```json
{"question":"用户问题", "history":[]}
```

本地模型使用相同接口，将 endpoint 指向本地推理服务；如果服务不支持 thinking
参数，增加 `--no-thinking-option`。这不自动启动或下载模型。单卡显存和实际回答
质量仍需使用真实 27B 服务验证，不能根据 API 模式测试推断。

## 开发集固定证据对照

`evaluate.py` 对同一模型比较原生 EXX prompt 与新 agent。必须显式给出题号，
输入文件和逐题输出只放私有目录。请求输入不包含 target，实验计划先于请求写入。

```bash
python experiments/premise_agent_20261115/evaluate.py \
  --data /private/dev46.jsonl --indices 1,4,13,43 --out /private/pilot01
```

当前实验是重复使用的开发集，报告动作类型一致性、格式/引用完整性与调用成本。
这些指标不能当作整题正确率，不能替代独立盲测或用来宣称模型准确率提升。

```bash
python -m unittest discover -s tests -p test_narrative_agent.py -v
```
