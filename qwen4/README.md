# 从一次前向读懂 Qwen4 与 Qwen3.8-Flash-Next

如果你在看训练日志，可能先遇到三个问题。模型的隐藏维度明明是 2048，为什么层间传的是 8192？为什么每四层才看到一次普通的 Q/K/V 投影？为什么第 2 层还在查一张巨大的词表？

我们拿 **Qwen4-35B-A3B** 走一遍图文前向，再把数值换成 **Qwen3.8-Flash-Next**。两份 Transformers 实现的解码器顺序相同。先记住三件事就能跟上代码。

- **层与层之间传四路状态**，注意力和专家每次只读出一份输入。
- **每四层一组**，前三层用 GDN，第四层用 QSA。每层都有自己的 MoE。
- **第 2 层多一次查表**，用原始 token ID 补充信息，随后照常做注意力和 MoE。

[图文入口](#input) · [四路残差](#gr) · [第 2 层查表](#ple) · [两种注意力](#attention) · [专家路由](#moe) · [配置对照](#config) · [源码导航](#code)

<a id="input"></a>
## 1. 一张图和一句话如何进入同一个解码器

训练样例中的 128×128 图片会先放大到 256×256，最后占 64 个视觉位置。图片、视频的预处理和 ViT 逐层结构见 [Qwen4-35B-A3B 如何把图片和视频变成视觉 token](vision.md)。

![图文前向路径，从占位符替换到输出词表分数](assets/overview.svg)

假设用户发来一张图片，问「图里有几只猫？」。预处理器会把文字切成 token，并在序列里给图片预留位置。这里用 **B** 表示批大小，**S** 表示包含这些位置的序列长度，**H** 表示每个位置的向量宽度。下文用逻辑形状，不含设备分片。

1. **文本入口**。每个 token ID 查一次词表，得到 `[B,S,2048]`。此时图片占位符也有向量。
2. **视觉入口**。假设处理后的网格 `image_grid_thw=[1,8,8]`，即一个时间组、纵横各 8 块。PatchEmbed 生成 64 个宽度为 1152 的向量。经过 27 个视觉块，Merger 把相邻的 2×2 块合成一个位置，得到 **16 个宽度为 2048 的向量**。
3. **合流**。`masked_scatter` 把这 16 个向量填入已经预留的 16 个位置。序列长度 S 保持原值。视频也走占位符替换，时间组可以更多。纯文本输入可直接跳过视觉入口。
4. **进主干**。模型准备位置编号，文本主干再准备旋转位置编码。视觉位置可以区分时间、行和列。原始 ID 另外留给第 2 层查表。

例如，假设其余文字和特殊标记共 48 个位置，加上 16 个图片位置，单条样本进入主干时就是 `[1,64,2048]`。后面跟踪的都是这同一批位置。

<a id="gr"></a>
## 2. 层间为什么会出现 8192 维

打开 [TextModel][text]，找到 `hidden_states.repeat(1, 1, self.config.hc_count)`。它把每个位置的向量复制四份。可以把 `[1,64,8192]` 看作 `[1,64,4,2048]`，最后两维分别表示残差分支和每路的宽度。

![一层内注意力与 MoE 分别读写四路残差](assets/layer.svg)

**残差**就是把进入子层前的状态保留下来，再加上本次计算的增量。这里有四份状态。Gated Residual（GR，门控残差）负责决定怎么读、怎么写。

| 跟进 [DecoderLayer.forward][layer] | 本例的形状 | 看哪个变量 |
|---|---|---|
| 读四路，分别归一化、按通道加权后取平均 | `[1,64,2048]` | 新的 `hidden_states` |
| 同时保留原状态及每个位置的四个写入权重 | `[1,64,8192]` 和 `[1,64,4]` | `hyper_input`、`injection_weights` |
| 运行一次注意力 | `[1,64,2048]` | `linear_attn` 或 `self_attn` |
| 把同一个输出按四个权重分别加回原状态 | `[1,64,8192]` | `hyper_input + injection.flatten(-2)` |
| 用更新后的状态重新读、算 MoE、再写回 | `2048 → 2048 → 8192`（末维） | `mlp_hyper_connection`、`mlp` |

四路起初相同，第一次写回时各路拿到的增量可以不同。**一个解码器层只跑一次注意力、一次 MoE**。看 hook 时要留意，同名的 `hidden_states` 在层内会反复改变宽度。

最后一层之后，`hyper_connection_mixer` 只读一次，收回到 `[1,64,2048]`。若保留全部位置，`lm_head` 给出 `[1,64,248320]` 的分数。只取最后一个位置做下一 token 预测时，输出可以缩到 `[1,1,248320]`。

<a id="ple"></a>
## 3. 第 2 层为什么又要 token ID

入口词表看单个 ID。PLE（Per-Layer Embedding）还看相邻 ID 的组合。配置写 `ple_layer_ids=[2]`，构造函数用 `layer_idx + 1` 判断，所以断点要放在 **`layers[1].ple`**，执行位置在这层第一次 GR 读取之前。

以连续三个 ID `[12,35,79]` 中的最后一个位置为例，假设中间没有样本边界。

```text
[35,79]     → 8 个二元组查表地址 ─┐
                                  ├→ 16 行 × 每行 128 维 → 拼成 2048 维
[12,35,79]  → 8 个三元组查表地址 ─┘                         │
                                                            ↓
第 1 层输出的四路状态 ──────────→ 控制每路写入量 ←── key / value 投影
         │                              ↓
         │                      门控结果 + 短卷积结果
         └─────────────────────── 加回四路状态 → 第 2 层 GDN
```

[查表模块][ngram] 只靠 ID 和边界信息就能确定行号。[写入模块][ple] 再用当前四路状态决定每路接收多少信息。**查哪些行可以提前知道，写入量要等上一层算完**。这正是训练框架可以提前取表的原因。

35B 的 16 个查表区间各约 1000 万行，每行 128 维，合计约 **204.8 亿个参数**。若按 BF16 存储，仅表权重就约 **38.1 GiB**。Flash-Next 每个区间约 2000 万行，每行 160 维，合计约 **512 亿个参数**。这是按配置估算的整表大小，忽略素数取整和补齐，不含梯度与优化器状态。每个位置只查 16 行。

<a id="attention"></a>
## 4. 每四层换一次注意力，历史信息存在哪里

![每组前三层 GDN 保留固定状态，第四层 QSA 用索引筛选历史位置](assets/attention.svg)

从 `layers[0]` 数到 `layers[3]`，依次是 **GDN → 带 PLE 的 GDN 层 → GDN → QSA**。下一组继续按 3+1 排列，PLE 只出现一次。每层各自管理历史状态。下面的缓存讨论针对逐 token 解码，训练整段序列时的激活和反向保存另算。

### GDN 怎样处理这 64 个位置

[Gated DeltaNet][gdn] 在源码中叫 `linear_attn`。可以把它理解为边读输入边更新一份历史摘要。

1. 输入 `[1,64,2048]` 经过 `in_proj_qkv` 和短因果卷积。卷积只用当前位置和前面的位置。
2. 拆成 Q、K、V。Q 和 K 各为 `[1,64,16,128]`，V 为 `[1,64,32,128]`。每组 Q/K 对应两组 V。另有 a、b 控制状态更新，z 用于输出门控。
3. 核心计算产生 32 个头的结果，拼起来宽 4096。门控归一化后，`out_proj` 投影回 2048，交给 GR 写回。

继续生成第 65 个 token 时，GDN 需要上一轮的递归状态和短卷积窗口。35B 每层每条序列有 32 份 `128×128` 的核心状态，Flash-Next 有 48 份。常规逐步解码时，这部分大小固定。

### QSA 怎样找到要看的历史位置

配置里的 `full_attention` 会构造 [TextAttention][qsa]。继续往里看，能找到 `self.indexer`。这个层实际执行 **Qwen Sparse Attention（QSA）**。读配置名容易漏掉选位置这一步。

- **核心分支**负责提供内容。Q 表示当前位置要查询什么，K 用于匹配，V 携带取回的内容。35B 有 16 个 Q 头、2 个 K/V 头，每头 256 维。Q 投影还会分出输出门。Q、K 处理位置编码后，历史 K/V 可留给下次解码。
- **索引分支**负责给出位置。[Indexer][indexer] 另做投影，每 4 个位置压成一个索引 key，先选完整组，再展开成原序列下标。核心注意力按这些下标限定可见范围，结果经过门控和输出投影回到 2048 维。

短样本看不出筛选效果。假设当前可见 **4099** 个有效位置，连续且无填充。共有 1024 个完整组和 3 个尾部位置。预算 2048 按 token 计，可选 512 个完整组，再带上尾部 3 个位置，最多看 **2051** 个位置。具体后端可能用掩码实现，实际读写量要看内核。

**下一步可能选到另一批组**，因此历史 K/V 仍需保留。按 BF16、单条序列、无分片估算，两个模型每个 QSA 层每增加一个位置，核心 K/V 增加 `2 × 2 × 256 × 2 = 2048` 字节，依次对应 K 和 V、头数、头宽、字节数。4096 个位置时，每层 8 MiB，35B 的 10 层共 80 MiB，Flash-Next 的 12 层共 96 MiB。这里还没计入索引缓存、GDN、PLE 和分配器开销。

<a id="moe"></a>
## 5. 每个位置会发给多少个专家

注意力负责让不同位置交换信息。接下来的 `mlp` 按位置处理向量。这里的 [SparseMoeBlock][moe] 包含两条分支，专家就是各自带参数的前馈网络。

![路由专家按权重合并，共享专家经门控后与之相加](assets/moe.svg)

继续用 64 个位置的例子。模型先把批和序列展成 `[64,2048]`。

| 步骤 | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---|---|
| 路由器给每个位置打分 | `[64,256]` | `[64,512]` |
| 选出专家编号及权重 | 各 `[64,8]` | 各 `[64,10]` |
| 按专家归组后的路由任务总数 | 512 份 | 640 份 |
| 另一个共享专家 | 处理全部 64 个位置 | 处理全部 64 个位置 |
| 路由结果与门控后的共享结果相加，恢复批维 | `[1,64,2048]` | `[1,64,2560]` |

35B 的单个专家中，gate 和 up 各把 2048 投影到 512，激活后逐元素相乘，再由 down 投影回 2048。这里的 gate 在专家内部。外面的路由器决定选哪些专家，`shared_expert_gate` 则调节共享分支的贡献。

看性能时，512 份任务只说明总量。某个专家可能拿到很多位置，另一个可能一个都没有。想确认负载是否均衡，可以按 `selected_experts` 中的编号统计每个专家拿到多少份。

<a id="config"></a>
## 6. 把 35B 的例子换成 Flash-Next

两份配置的层次关系相同，具体宽度和数量如下。35B 取自示例加载的 `Qwen4-35B-A3B/config.json`，Flash-Next 取自 [Qwen 发布的 config.json](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)。

| 配置项 | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---:|---:|
| Transformers 模型类型 | `qwen4_moe` | `qwen4_exp` |
| 视觉层数 / 宽度 / 合并后宽度 | 27 / 1152 / 2048 | 27 / 1152 / 2560 |
| 文本层数 | 40（30 GDN + 10 QSA） | 48（36 GDN + 12 QSA） |
| 子层宽度 H / 四路总宽 | 2048 / 8192 | 2560 / 10240 |
| GDN 的 Q、K、V 头数，每头 128 维 | 16 / 16 / 32 | 16 / 16 / 48 |
| QSA 的 Q、K、V 头数，每头 256 维 | 16 / 2 / 2 | 24 / 2 / 2 |
| 路由专家总数 / 每位置选中 / 共享专家 | 256 / 8 / 1 | 512 / 10 / 1 |
| 专家中间宽度 | 512 | 640 |
| PLE 所在层 / 查表拼接宽度 | 第 2 层 / 2048 | 第 2 层 / 2560 |
| 输入词表大小 | 248320 | 248320 |
| `max_position_embeddings` | 1,048,576 | 262,144 |

两份配置还都声明了 1 层 MTP（多 token 预测）。本文沿 Transformers 的常规 `ForConditionalGeneration.forward` 读到 `lm_head`，主干层数只统计 `language_model.layers`。位置配置上限也要和训练样本长度分开看，示例的 `cutoff_len` 是 4096。

<a id="code"></a>
## 7. 打开源码，先跟哪几个断点

推荐先看第 2 层和第 4 层，再回到最外面的模型。下表链接固定到 Transformers **v5.26.0**，两份建模文件均与示例环境中的对应文件逐字节一致。

| 想确认的事情 | 35B · Qwen4Moe | Flash-Next · Qwen4Exp |
|---|---|---|
| 图文如何合并 | [Model](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L2037) | [Model](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L2210) |
| 四路从哪里开始、在哪里结束 | [TextModel](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1576) | [TextModel](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1588) |
| 一层内的执行顺序 | [TextDecoderLayer](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1522) | [TextDecoderLayer](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1487) |
| 四路如何合并 | [TextGatedResidual](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1491) | [TextGatedResidual](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1213) |
| 如何得到查表行号 | [TextNGramEmbedding](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L796) | [TextNGramEmbedding](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1290) |
| 查到的值怎样写回 | [TextPLELayer](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L912) | [TextPLELayer](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1406) |
| 前三层的注意力 | [TextGatedDeltaNet](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L461) | [TextGatedDeltaNet](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L537) |
| 第四层怎样挑位置 | [TextQSAIndexer](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1292) | [TextQSAIndexer](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L915) |
| 第四层怎样使用索引 | [TextAttention](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1399) | [TextAttention](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1022) |
| 两条专家分支怎样合并 | [TextSparseMoeBlock](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L728) | [TextSparseMoeBlock](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1191) |
| 何时进入词表投影 | [ForConditionalGeneration](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L2591) | [ForConditionalGeneration](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L2595) |

### 和 FSDPTraining 对照

`examples/qwen4_moe/finetune_qwen4_35B.sh` 用 8 个进程启动 `fsdp_training/train/trainer.py`，传入同目录的 `qwen4_35B_config.yaml`。该配置注册的 `fsdp_training/models/qwen4_moe/modeling_qwen4_moe.py` 继承了 `fsdp_turbo` 的实现。直接调试训练时，先确认调用栈里的实际类。

| 看到的配置 | 回到结构图找哪里 |
|---|---|
| `fsdp_plan`、`recompute_plan` | 看视觉块和完整解码器层的边界。重计算时同一个层的前向可能再次出现。 |
| `vocab_parallel_size: 8`、`host_by_cpu`、`dedup`、`prefetch` | 找第 2 层的 `ple.ple_embedding.ngram_embedding`。这张表按词表分片，配置了 CPU 托管、去重和预取。 |
| `qhc_implementation`、`gdn_implementation`、`lightning_indexer_v2_implementation` | 分别对应四路残差、线性注意力、稀疏注意力的索引计算。融合后算子数量可能改变。 |
| `use_grouped_expert_matmul`、`use_fused_expert_permute` | 对应按专家整理输入、批量执行专家矩阵乘法。 |
| `enable_chunk_loss`、`impl_type: cce` | 看输出头和损失计算的交界。估算峰值显存时，需核实实现是否同时保留完整 logits。 |

**读完可以用三个断点自测。** 给 35B 一条长 64 的样本，`layers[1]` 入口应看到末维 8192，`layers[3].self_attn` 入口应看到 2048，`layers[3].mlp.gate` 应为每个位置选出 8 个编号。换成 Flash-Next，三个数字依次变成 10240、2560 和 10。

### 延伸阅读

[jamez-bondos 的 Qwen3.8-Flash-Next 学习笔记](https://github.com/jamez-bondos/blog/issues/3) 详细讲了混合注意力、四路残差与 N-gram 查表。本文参考了这三个主题，按前向执行顺序重画结构图。想继续了解设计动机，可以读 [Qwen3.8-Flash-Next 技术报告](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/69885871a64393807d988b27b1b5e380e8f28526/tech_report.pdf)。

[text]: https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1576
[layer]: https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1522
[ngram]: https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L796
[ple]: https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L912
[gdn]: https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L461
[qsa]: https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1399
[indexer]: https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1292
[moe]: https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L728
