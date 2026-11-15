# A100 推理验证与服务桥接补充记录

2026-11-15，在用户明确授权后共享 A100 剩余显存执行顺序短任务。
加载前要求至少 22 GiB 空闲，PyTorch 分配器上限设为 20 GiB。
本次任务均已退出，结束时 GPU 进程列表仅有原先两个任务。

## 模型与解码验证

使用历史冻结的 packed 3bit 27B 骨干及 input/v2 adapter。
851 个骨干文件通过 SHA256 校验，两版 adapter 的 preflight 均通过。
环境为 torch 2.11.0+cu130、transformers 5.6.2、triton 3.6.0，
相关 Transformers 源码哈希与历史环境一致。
FLA 与 causal-conv 快速内核缺失，运行采用 PyTorch fallback。

| 项目 | 范围 | 结果 |
|---|---|---|
| input 完整输出 | 开发题 1，181 token | HF 与显式缓存解码的全部 181 步 logits 逐位一致，token 一致，历史输出复现 |
| input 缓存重放 | 固定历史轨迹第 0、1、2、7、31 步 | 各步 top-1 一致，最大 logit 差 0.125，最大 KL 约 0.000899 |
| v2 完整输出 | 开发题 1，600 秒限额 | 超时退出，退出码 124，缺少完整等价性判定 |
| v2 前缀重试 | 开发题 1，8 token | 两条路径的 8 步 logits 逐位一致，均匹配历史输出前 8 token |
| v2 缓存重放 | 固定历史轨迹第 0、1 步 | top-1 一致，最大 logit 差 0.125，最大 KL 约 0.001290 |

input 完整验证耗时 478.27 秒，峰值 allocated 约 9.40 GiB、reserved 约 10.58 GiB。
v2 前缀 worker 耗时 140.99 秒，峰值 allocated 约 9.46 GiB、reserved 约 10.38 GiB。
共享负载及 fallback 会影响耗时，4090 的实际性能仍需实测。
未检查的重放步仍待验证，v2 完整回答也仍待验证。

v2 前缀文件中的 `historical_reproduced=false` 来自长度比较。
该次输出仅 8 token，历史输出为 190 token。
独立比较文件确认两个生成序列都等于历史序列的前 8 token。

## 原生 27B API 桥接

新增 `bonsai_service.py` 和 `scripts/run_bonsai_api.py`。
服务串行执行，使用每次请求的新缓存，提供 `/health`、`/v1/models` 和
`/v1/chat/completions`。input 保留历史 HF 生成路径，v2 调用冻结的
`greedy_generate`，保留 prefix 的 prefill/decode 切换。
响应记录原始 token、adapter/manifest 哈希、prompt 哈希、usage 与显存峰值。
超出上下文预算时显式报错，保留完整证据。

实测 input adapter，固定开发题 19，每组一次调用、相同 384-token 输出上限。

| 提示 | 输出 token | 耗时（秒） | JSON / EOS | 内容检查 |
|---|---:|---:|---|---|
| 历史原生提示 | 165 | 130.18 | 通过 / 正常结束 | token 序列完整复现历史输出 |
| 原生提示加通用前提提醒 | 162 | 124.15 | 通过 / 正常结束 | 仍存在所问主体错配 |

问题询问维多利亚碎片大厦对哥伦比亚军方的影响。
两份回答都转而描述维多利亚公爵/军方的反应，缺少哥伦比亚方面的证据。
通用提醒改变了部分人物措辞，核心问题仍然存在。
该样本支持 input 服务传输与历史原生输出复现，对提示改动的内容收益尚缺证据。
v2 服务 HTTP 生成、27B 完整 RAG/前端，以及新 `NarrativeAgent` schema 的
adapter 适配仍待实测。

## 通用二次复核对照

复用新家族 16 题已保存的 GLM-5.3 原生初稿，每题追加一次通用正确性复核。
运行前校验数据哈希与模型身份，原生初稿阶段复用缓存。

| 指标 | 原生单次 | 原生加通用复核 | 前提/角色 agent |
|---|---:|---:|---:|
| 样本数 | 16 | 16 | 16 |
| 有效管线调用数 | 16 | 32 | 41 |
| 合计模型耗时（秒） | 47.99 | 101.697 | 154.56 |

通用复核本次新增 16 次调用，耗时 53.71 秒，有效两阶段总 token 为 78,676。
16 份结果均可解析 JSON 和动作字段，整题正确率尚待评价。
前提/角色 agent 存在 schema 修复调用，实际调用预算与固定两次复核有差异。

选例阅读发现，通用复核仍保留第 1 题的否定关系翻转，也保留第 3 题在
`follow_up_hypothesis.dialogue_context` 中虚构合作事件的问题。
第 8 题删除了缺少证据的“干竹”措辞。
这些选例需要后续逐题内容审阅。该 16 题标签来自助手拟定，独立人工金标仍待补充。

## 软件检查与证据

9 项 bridge/API 兼容测试和 13 项 narrative-agent 回归测试通过，共 22 项。
既有 API runner 转换再由 bridge 渲染，全部 46 个历史 prompt 字节一致。
远端默认 API 追加指令和 JSON token 下限保留原值，本地 preset 显式关闭这两项，
并允许 loopback 服务省略 API key。Chat Completions 与 Responses 均覆盖这些选项。

私有原文、逐次回执及日志位于研究运行目录的 `private/`。
首个 A100 回传包含 32 个已校验文件，SHA256 为
`86d796a583f2e7fc56f18698e2d7752e9540466555c60371da65c478e242afdc`。
后续前缀回传包含 9 个已校验文件，SHA256 为
`79d3da886a68960e47279fa6c06bd670d9b3a312d389340362ed9335ac5ccb38`。
两包已保存在本地并同步至 241，逐文件校验通过。

后续研究将评估训练侧的前提辨识、人物绑定与校准复核数据。
现有新家族 16 题继续用于评估，训练候选需另行构建与审阅。
当前观测尚不足以支持质量晋升。

## 启动 27B 原生服务

在历史兼容 Python 环境中执行，`MODEL_SOURCE` 指向包含 `backend.py`、
`ptuning_v2_hybrid.py`、`official/` 和 `artifact/` 的冻结源目录，
`INPUT_ADAPTER` 指向历史 input adapter 目录。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_bonsai_api.py \
  --source "$MODEL_SOURCE" --adapter "$INPUT_ADAPTER" --arm input \
  --port 18766 --memory-limit-gib 20 --min-free-gib 22 \
  --max-requests 2 --idle-timeout 120
```

共享短测可在外层增加 `timeout --signal=INT --kill-after=20s 600s`，
该时限覆盖启动与生成。`--max-requests` 限制模型请求次数，
`--idle-timeout` 在空闲达到指定秒数后退出。
服务固定绑定 loopback，跨机器访问通过 SSH 转发。

实验性原生 reader preset 的入口为既有 CPU API runner。
需事先准备模型服务、检索索引和 embedding 模型。

```bash
python api-mode/run_api_inference.py \
  --runtime-config configs/runtime_cpu_api_bonsai27b_reader.json \
  --embedding-model /path/to/embedding-model \
  '用户问题'
```

该 preset 的完整检索请求仍待实测。
前述 `scripts/run_narrative_agent.py` 前端使用更丰富的输出契约，
需完成独立 adapter 验证后再连接此原生 reader 服务。
