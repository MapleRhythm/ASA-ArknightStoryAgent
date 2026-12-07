# ASA 剧情回答改进实验（2026-12-07）

本轮主指标是相同问题、相同完整证据下的整题回答成功率。基线为原生 3bit 27B input adapter。候选包含继续训练、提示、公开模型替换以及远端 API。

实验协议和数据隔离见 [PROTOCOL.md](PROTOCOL.md)。正式评测保存匿名双输出、逐题来源裁决、文件哈希、原始生成和调用凭据统计。全文剧情、题面及逐题裁决作为私有研究资产保存，公开仓库仅提供代码和汇总。

## 两阶段 API reader

第一阶段逐一整理子问、核对事件前提、区分说话人和行为者、摘录包含主体与阶段的原文，并记录未说明的信息。第二阶段收到问题、全部原文和待核对的资料草稿，重新核查并生成原生 `supported_facts` / `evidence_ids` 输出。两次请求都保留全部原文；没有使用题目参考答案、人物名单过滤或按题型硬编码路由。

生产实现位于 `src/asa_arknight_story_agent/source_plan_reader.py`，固定提示位于同目录 `source_plan_prompts.py`。API 模式使用 CPU 检索。选择 `--reader-policy source-plan` 后，规划最多 4096 token、成稿最多 3072 token、temperature 为 0、关闭供应商思考选项。开发选择使用 `glm-5.3`；供应商别名不等于可固定的权重版本。

在已有 Python 环境、完整索引和嵌入模型就绪后，从仓库根运行：

```powershell
# 在当前进程环境中设置 ASA_MODEL_API_KEY；不要将凭证写入脚本或提交。
python scripts/run_narrative_agent.py `
  --reader-policy source-plan `
  --index-dir <完整索引目录> `
  --embedding-model <嵌入模型目录> `
  --endpoint https://open.bigmodel.cn/api/coding/paas/v4/chat/completions `
  --model glm-5.3 --port 8765
```

浏览器打开 `http://127.0.0.1:8765/`，或向 `/api/ask` 提交 `{"question":"你的剧情问题"}`。返回的引用编号对应响应内完整 `evidence`；前端可展开原文。

规划失败时第二阶段接收显式 `null` 草稿并保留失败记录。引用编号不存在、原生结构无效或超出证据预算会显式失败；不会通过删去事实或裁剪原文来掩盖失败。编号有效只代表引用位置存在，不能保证语义得到支持。

## 复现与适用范围

`build_two_pass_inputs.py` 从题面和完整原文构造请求；`generate_api.py` 保存两阶段实际请求哈希、供应商响应、token 用量和耗时。`summarize_content.py` 计算配对成功率差和按来源家族重采样的区间。Neon 只负责调研、研究和提出方案，主代理负责实现、实验和裁决。

固定证据评测衡量最终阅读阶段。普通检索入口和前端功能验证不构成全链路准确率评测；多轮对话历史也未在本轮质量测试中单独验证。API 候选同时改变模型和推理协议，不能将其差值归因于单个提示、继续训练或本地 27B。题目草稿与候选回答同属 GLM 系列，存在同源偏差；助手来源复核不等于独立人工金标。
