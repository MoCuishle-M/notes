# Qwen4-35B-A3B 如何把图片和视频变成视觉 token

训练样例里的一张 **128×128** 图片，经过预处理后变成 **256×256**。ViT 处理 **256 个 patch**，最后交给文本模型 **64 个视觉向量**。同样是 64 个视觉位置，视频可以用四组画面，每组占 16 个位置。

这里的 patch 指从像素中切出的一小块。数 token 时先看你在哪一层。ViT 里每个 patch 占一行，文本模型里每个视觉向量占一个位置。**训练数据先预留位置，ViT 再算出填入这些位置的向量。**

[数据集](#data) · [图片](#image) · [视频](#video) · [ViT 结构](#vit) · [填回文本序列](#insert) · [调试](#debug)

![图片和视频的预处理、网格、注意力分段及视觉位置对照](assets/vit-input.svg)

本文使用 FSDPTraining 的 `examples/qwen4_moe/qwen4_35B_config.yaml` 和权重目录 `/mnt/weight/Qwen4-35B-A3B`。图片来自配置里的真实样例，视频用 8 张合成帧验证预处理。文中的尺寸均按单条样本、无分片来读。

<a id="data"></a>
## 1. 一条训练数据如何进入模型

配置中的数据文件是 `mock_data_pic_num_1_128x128_textlen_256_num_samples_8.json`，共 8 条图文样本。下面保留字段结构，缩短了问答内容。

```json
{
  "messages": [
    {"role": "user", "content": "<image>\n请描述这张图片。"},
    {"role": "assistant", "content": "画面里有一只猫。"}
  ],
  "images": ["test_pic_h128_w128.jpg"]
}
```

`<image>` 表示图片在对话中的位置。文件名来自 `images`，相对路径从 `dataset_dir` 下查找。多张图按出现顺序逐一对应，插件会先核对占位符和文件数量。

```mermaid
flowchart TD
    A["JSON 记录 · messages 和 images 或 videos"] --> B["align_dataset · 整理对话和媒体路径"]
    B --> C["按需读取样本 · SupervisedDatasetProcessor"]
    C --> D["process_messages · 读媒体，得到网格，展开占位符"]
    D --> E["对话模板和 tokenizer · input_ids 与 labels"]
    E --> F["Collator · 组批和补齐"]
    F --> G["文本序列 · input_ids / attention_mask / labels"]
    F --> H["get_mm_inputs · 按批处理媒体"]
    H --> I["像素块和 grid_thw"]
    G --> J["model.forward"]
    I --> J
```

这份配置用 `dataset_type: lf`，默认走 ShareGPT 格式的监督微调。可以从 `fsdp_training/data/datasets/lf/` 下的这几个位置跟代码。

| 步骤 | 代码位置 | 看什么 |
|---|---|---|
| 读数据 | `vlm_dataset.py` → `get_vlm_dataset` | `align_dataset` 整理字段。由于 `preprocess_on_fly: true`，用 `set_transform` 在取样时编码。 |
| 展开视觉位置 | `registery/templates.py` → `qwen4_vl_nothink` | 模板选用 `qwen3_vl` 插件，实际执行 `registery/plugins.py` 的 `Qwen3VLPlugin.process_messages`。 |
| 编码问答 | `func_utils/convert.py` → `SupervisedDatasetProcessor._encode_data_example` | 按模板编码，长度上限 4096。由于 `train_on_prompt: false`，问题和其中的视觉位置在 `labels` 中标为 `-100`，答案参与损失计算。 |
| 组批 | `registery/collators.py` → `DataCollatorForQwen3vl` | 调用 `func_utils/collator.py` 的 `MultiModalDataCollatorForSeq2Seq`，把样本整理成模型需要的批次张量。 |

### 组批时，哪些维度要补齐

**对话序列按长度补齐。** 先数每条样本的 `input_ids`，包括文字、对话标记和已经展开的视觉占位符。取本批最长的长度，向上取整到 8 的倍数。当前配置 `micro_batch_size=1`，假设一条样本有 301 个位置，右侧补 3 个位置，得到 `[1,304]`。如果一批有两条，长度分别为 301 和 310，就都补到 312。

| 两条样本的例子 | 原长度 | 右侧补齐 | 补齐后 |
|---|---:|---:|---:|
| 样本 A | 301 | 11 | 312 |
| 样本 B | 310 | 2 | 312 |

补齐位置的 `input_ids` 填 tokenizer 的 padding ID，`attention_mask` 填 0，`labels` 填 `-100`。三个张量均为 `[2,312]`。这里的 8 约束序列长度，`cutoff_len=4096` 控制编码时的长度上限。

**图片按 patch 行拼接。** 假设 A、B 各带一张图片，处理后的尺寸分别为 256×256、256×512。两张图可以保留各自的尺寸，处理器按顺序拼接像素块，用网格记录每张图占多少行。

| 图片 | `image_grid_thw` 的一行 | 像素块 | 对话中的 `image_pad` 数量 |
|---|---|---|---:|
| A | `[1,16,16]` | `[256,1536]` | 64 |
| B | `[1,16,32]` | `[512,1536]` | 128 |

这批数据的 `pixel_values` 为 `[768,1536]`，`image_grid_thw` 为 `[2,3]`。ViT 按网格把 768 行分为两段。视频另用 `pixel_values_videos` 和 `video_grid_thw`，按同样的方式收集。

**为什么调试时会看到两次图片处理？** 第一次 `process_messages` 调用 `_get_mm_inputs`，用网格算出要插入多少个占位符。样本保留媒体路径，组批时 `get_mm_inputs` 再调用同一套预处理，生成送给模型的像素张量。两次都发生在模型前向之前。

<a id="image"></a>
## 2. 图片从 128×128 变成 64 个视觉位置

### 先看最终尺寸

`load_tokenizer` 加载权重目录里的 `Qwen4VLProcessor`。训练插件先处理原图，再调用它的 `image_processor`。这两步有各自的尺寸设置。

| 处理位置 | 生效的设置 | 样例结果 |
|---|---|---|
| `Qwen3VLPlugin._get_mm_inputs` → `_regularize_images` | YAML 的 `image_min_pixels=1024`、`image_max_pixels=262144`，转为 RGB | 128×128 共 16384 像素，保留原尺寸 |
| `Qwen2VLImageProcessor.resize` | 权重目录 `preprocessor_config.json` 中 `size.shortest_edge=65536`、`size.longest_edge=16777216` | 面积下限为 65536，放大到 256×256，边长对齐到 32 的倍数 |

**第一步控制训练数据的像素量。** 插件用原图的宽乘高判断是否超出 YAML 的范围，超出时按比例缩放。面积合规时跳过这一步缩放，仍会检查 RGB、极短边和极端宽高比。

**第二步确定 ViT 实际使用的网格。** 处理器把两个 `edge` 字段传给 `smart_resize` 作为面积下限和上限。它先把宽、高分别取整到最接近的 32 的倍数，再检查取整后的面积。面积太小就按比例放大并向上对齐，太大就按比例缩小并向下对齐。已经满足两项条件的图片保持原尺寸。[smart_resize 源码](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L63)

为什么对齐到 32？一个 patch 的边长是 16 像素，Merger 每次合并相邻的 2×2 块。宽、高都能被 32 整除，切出来的 patch 行数和列数就都是偶数，每一块都能参与合并。面积下限是这套处理器的配置，决定小图至少保留多少个视觉位置。放大可以增加位置数，原图的细节仍由原始像素决定。

| 原图（高×宽） | 插件处理后 | 处理器输出 | 视觉位置数 |
|---|---|---|---:|
| 128×128 | 128×128 | 256×256，满足面积下限 | 64 |
| 300×500 | 300×500 | 288×512，宽高分别对齐 | 144 |
| 512×512 | 512×512 | 512×512 | 256 |
| 1024×1024 | 512×512，满足 YAML 上限 | 512×512 | 256 |

这份配置下，最终尺寸要看第二步的结果。对于图片，视觉位置数等于处理后的高除以 32，再乘以宽除以 32。

### 再看像素怎么排成行

1. RGB 像素从 0～255 缩放到 0～1，再按每个通道的均值 0.5、标准差 0.5 归一化，得到约 −1～1 的数值。
2. `patchify` 按 16×16 切块。单张图片沿时间维复制一次，满足每块需要 2 帧的输入格式。
3. 每一行依次放入通道、时间、块内行和块内列的数据，宽度为 `3 × 2 × 16 × 16 = 1536`。相邻的 2×2 块会排到连续四行，方便最后合并。

```text
image_grid_thw = [[1, 16, 16]]     1 个时间组 × 16 行 × 16 列
pixel_values   = [256, 1536]       256 块，每块 1536 个像素值
视觉占位符数量  = 1 × 16 × 16 ÷ 4 = 64
```

`process_messages` 把一个 `<image>` 替换成下面的结构。中间的 64 个位置都用同一个特殊 token ID。

```text
<|vision_start|>  [<|image_pad|> 重复 64 次]  <|vision_end|>
    248053                248056                 248054
```

因此这一段占 66 个序列位置，其中 64 个会被视觉向量替换。总览里的 `[1,8,8]` 是另一组假设的处理后网格。这里按训练样例实际输出计算。[模型总览](README.md#input)

<a id="video"></a>
## 3. 视频如何按时间组产生视觉位置

当前样例只配置了 `attr.images`。换用纯视频数据时，把该映射改成 `videos: videos`。如果每条记录都同时提供 `images` 和 `videos` 字段，可以保留两项映射，空媒体用空列表。下面用一条视频、一轮问答说明。

```json
{
  "messages": [
    {"role": "user", "content": "<video>\n视频里发生了什么？"},
    {"role": "assistant", "content": "一只猫跳上了桌子。"}
  ],
  "videos": ["clip.mp4"]
}
```

### 从文件抽帧到时间网格

假设视频为 4 秒、25 fps，共 100 帧，原始画面为 256×256。下面的文件抽帧过程按源码推算，后续处理用 8 张 128×128 合成帧验证。

1. `Qwen2VLPlugin._regularize_videos` 是 `Qwen3VLPlugin` 继承来的方法。用 PyAV 打开文件，按 `video_fps=2.0` 计算目标帧数，受原始帧数和 `video_maxlen=64` 限制。这个例子取 8 帧。
2. `_get_video_sample_indices` 用 `np.linspace` 从首帧到末帧均匀取样，转成整数下标。这里是 `0, 14, 28, 42, 56, 70, 84, 99`。若取出奇数帧，插件复制最后一帧补齐。
3. 按 `video_max_pixels=16384` 逐帧缩放，正方形画面变成 128×128。随后 `Qwen3VLVideoProcessor` 根据视频元数据和自身配置处理帧数、尺寸和归一化。本例保持 8 帧、128×128。
4. `patchify` 每两帧组成一组。同一空间位置的两块 16×16 像素拼成一行。4 组各有 8×8 块，合计 256 行。详见 [视频处理器](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py#L227)。

```text
video_grid_thw      = [[4, 8, 8]]       4 个时间组 × 8 行 × 8 列
pixel_values_videos = [256, 1536]       每组 64 行
每组视觉位置         = 8 × 8 ÷ 4 = 16
整个视频视觉位置      = 4 × 16 = 64
```

### 一个视频为什么有四对起止标记

插件给每个时间组加一个时间戳，再分别包上视觉起止标记。时间戳来自传给视频处理器的帧索引和 fps。这里使用采样后序列的索引 0～7，按两帧的时间中点计算，格式化到一位小数。以下是这组帧的实际展开结果，方括号内为简写。

```text
<0.2 seconds><|vision_start|>[<|video_pad|> × 16]<|vision_end|>
<1.2 seconds><|vision_start|>[<|video_pad|> × 16]<|vision_end|>
<2.2 seconds><|vision_start|>[<|video_pad|> × 16]<|vision_end|>
<3.2 seconds><|vision_start|>[<|video_pad|> × 16]<|vision_end|>
```

每个 `video_pad` 的 ID 是 248057。时间戳由 tokenizer 编码，和起止标记一起占用额外的序列长度。

**多视频样本要特别检查。** 当前 `registery/plugins.py` 第 316 行从第一条视频取时间组数，第 339 行按消息下标取视频元数据。若同一条对话中有多段视频，或视频在后续轮次出现，可能遇到分组计数错误或索引越界。这里的例子把唯一的视频放在第一条用户消息里。

<a id="vit"></a>
## 4. ViT 的完整结构

图像走 `get_image_features`，视频走 `get_video_features`，后者直接复用前者。两条路径使用同一套 `model.visual` 权重。模型把像素转换成视觉模块的 dtype，再传入 `Qwen4MoeVisionModel.forward`。下图的 N 是本次调用中所有媒体的 patch 总数。

![ViT 的 PatchEmbed、位置编码、27 个视觉块、Merger 及文本入口](assets/vit-flow.svg)

### 4.1 PatchEmbed 把像素投影到 1152 维

`pixel_values` 和 `pixel_values_videos` 都是二维张量。以图片为例，模型先把 `[256,1536]` 还原成 `[256,3,2,16,16]`。此时 Conv3d 把每个 patch 当成一条输入，卷积核和步长都是 `[2,16,16]`。每个块刚好做一次投影，输出 `[256,1152,1,1,1]`，展平为 `[256,1152]`。

网格 `grid_thw` 还决定了三个量。

| 量 | 作用 |
|---|---|
| `pos_embed` | 从可学习的 48×48 位置表做双线性插值，得到每个 patch 的 1152 维位置向量，直接加到 PatchEmbed 输出上。 |
| `position_embeddings` | 用每块的行、列坐标生成二维 RoPE 的 cos、sin，传给每个视觉块中的 Q、K。 |
| `cu_seqlens` | 记录每段注意力在展平序列中的起止位置。每个时间组单独占一段。 |

### 4.2 27 个 VisionBlock 如何处理这些向量

![一个视觉块的两次残差加法、QKV 投影、RoPE、注意力和 MLP](assets/vit-block.svg)

每层先做一次注意力，再做一次前馈网络。两次计算都先做 LayerNorm，然后把输出加回各自的输入。27 层各有自己的参数，整个过程保持 `[256,1152]`。

- **注意力**。一次线性投影产生 3456 维，拆成 Q、K、V。每路按 16 个头展开，单头宽度 72。Q、K 应用二维 RoPE，随后做双向注意力，拼回 1152 维并做一次输出投影。
- **MLP**。先从 1152 维扩到 4304 维，经过 GELU，再投影回 1152 维。视觉块使用普通的前馈网络。

同样是 256 行，注意力范围由 `cu_seqlens` 决定。它是每段长度的累加值，首项为 0。源码中 `merge_temporal` 默认为 `False`。[视觉分段函数](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/vision_utils.py#L42)

| 输入 | `cu_seqlens` | 每个 patch 在 ViT 中能看到的范围 |
|---|---|---|
| 一张图 | `[0, 256]` | 整张图的 256 块 |
| 8 帧视频 | `[0, 64, 128, 192, 256]` | 同一时间组的 64 块 |
| 两张同尺寸样例图 | `[0, 256, 512]` | 各自图片的 256 块 |

视频中两帧的信息在 PatchEmbed 已经合到同一块里。不同时间组的视觉向量随后进入同一条文本序列，后面的组可以在文本主干中读取前面的组。

**对照 NPU 算子。** 在 FSDPTurbo 的 `modeling_qwen4_moe.py` 第 2186、2187 行，Q 和 K 分别调用 `rope`。按示例配置，默认走 `ascendc` 后端的 `torch_npu.npu_rotary_mul`。视觉注意力随后走 `flash_attention_2`，使用 `1TND` 布局和上述分段信息。

### 4.3 Merger 为什么能直接用 view 合并四块

![每个同色的 2×2 区域在展平后占连续四行，输出一个视觉向量](assets/vit-merge.svg)

上图截取一个时间组左上角的 4×4 区域，数字表示块在展平序列中的行号。预处理时，图片和视频都先按 2×2 区域排序，再排区域里的四块。比如左上角四块按左上、右上、左下、右下排成第 0～3 行。

经过 27 层之后，位置顺序仍然保留。`Qwen4MoeVisionPatchMerger` 先对每一行做 1152 维的 LayerNorm，再用 `view` 把连续四行拼起来。

```text
[256, 1152]  →  LayerNorm  →  [256, 1152]
             →  view       →  [64, 4608]    4 × 1152
             →  linear_fc1 →  [64, 4608]
             →  GELU       →  [64, 4608]
             →  linear_fc2 →  [64, 2048]
```

这一步只合并空间上的 2×2 块。时间组数保持不变。图片由 `[1,16,16]` 变成 `[1,8,8]` 个视觉位置，视频由 `[4,8,8]` 变成 `[4,4,4]` 个视觉位置。

<a id="insert"></a>
## 5. 视觉向量如何进入文本模型

`Qwen4MoeVisionModel` 返回两个结果。跟踪 hook 时，先确认读的是哪个字段。

| 输出 | 本例形状 | 含义 |
|---|---|---|
| `last_hidden_state` | `[256,1152]` | 最后一个视觉块的输出 |
| `pooler_output` | `[64,2048]` | Merger 输出，供文本模型使用 |

`get_image_features` 按每份媒体的 `T × H × W ÷ 4` 拆分 `pooler_output`。例如同一批有两张图，网格分别为 `[1,16,16]` 和 `[1,16,32]`，就会拆成 64 行和 128 行。

```mermaid
flowchart TD
    A["input_ids · B × S"] --> B["embed_tokens · B × S × 2048"]
    A --> C["按 248056 和 248057 找出占位符"]
    D["图片或视频的像素块和网格"] --> E["model.visual · ViT 和 Merger"]
    E --> F["每个视觉位置一个 2048 维向量"]
    B --> G["masked_scatter · 替换指定位置"]
    C --> G
    F --> G
    G --> H["inputs_embeds · B × S × 2048"]
    H --> I["language_model · 复制为四路残差"]
```

文本词表先给所有 ID 生成向量，包括视觉占位符。模型用 `get_placeholder_mask` 找到相应位置并检查数量，然后用 `masked_scatter` 替换这些位置的向量。以样例图为例，64 个位置各换入一个 2048 维向量，序列长度 S 保持不变。

所以调试时会看到 **64 个相同的 ID 对应 64 个不同位置的视觉特征**。原始 ID 仍可供第 2 层的 PLE 查表使用。接下来的四路残差和混合注意力见 [模型结构总览](README.md#gr)。

<a id="debug"></a>
## 6. 一条样本有多张图，怎样计算序列长度

以下公式适用于一条未拼接的图文样本，假设序列完整保留。用**预处理后的**高、宽计算。若已经拿到 `image_grid_thw`，直接用每行的 `[1,h,w]`，其中 `h=H/16`、`w=W/16`。

| 要算的长度 | 公式 |
|---|---|
| 第 i 张图片在 ViT 中的长度 | `Pᵢ = (Hᵢ / 16) × (Wᵢ / 16) = hᵢ × wᵢ` |
| ViT 输入总行数 | `P = Σ Pᵢ`，各图独立做注意力 |
| LLM 中的视觉向量数 | `V = P / 4` |
| LLM 有效序列长度 | `S = L + V + 2 × 图片数` |
| 本配置单条样本补齐后的长度 | `8 × ceil(S / 8)` |

`L` 是套用对话模板、分词后的其他 token 数，包含系统提示、问题、答案、角色标记、换行等。每张图另占一对 `vision_start` 和 `vision_end`。如果直接数已经展开的 `input_ids`，这些位置已包含在内。

| 预处理后的图片 | ViT 各段 | ViT 总长 | 视觉向量数 | 假设 L=100 时的有效长度 | 补齐后 |
|---|---|---:|---:|---:|---:|
| 3 张 256×256 | 256、256、256 | 768 | 192 | 298 | 304 |
| 256×256、256×512、512×512 | 256、512、1024 | 1792 | 448 | 554 | 560 |

用 [image_lengths.py](image_lengths.py) 从尺寸计算，或直接从 Collator 的输出读实际长度。尺寸模式假设没有截断，批次模式会检查图片占位符数量。

```bash
python image_lengths.py 256x256 256x512 512x512 --other-tokens 100
```

```python
from image_lengths import from_batch

print(from_batch(batch))
```

## 7. 调试时怎样核对数量

在 Collator 返回后，取当前批次的字典作为 `batch`。下面的检查适用于这份 35B 配置。第一项核对 ViT 输入，第二项核对文本中预留的位置。

```python
for pixels_key, grid_key, pad_id in [
    ("pixel_values", "image_grid_thw", 248056),
    ("pixel_values_videos", "video_grid_thw", 248057),
]:
    if grid_key not in batch:
        continue

    grid = batch[grid_key]
    patch_counts = grid.prod(dim=-1)
    visual_counts = patch_counts // 4
    pad_count = (batch["input_ids"] == pad_id).sum().item()

    print(grid_key, grid.tolist(), "每份媒体的视觉位置", visual_counts.tolist())
    assert batch[pixels_key].shape == (patch_counts.sum().item(), 1536)
    assert pad_count == visual_counts.sum().item()
```

如果第二项失败，先看 `process_messages` 展开的占位符数量，再看 `_encode_data_example` 是否因 `cutoff_len=4096` 截掉了一部分。多视频样本还要核对每条视频的时间组数和对应的元数据。

### 源码断点

训练侧路径相对于 `FSDPTurbo/fsdp_turbo/models/qwen/qwen4_moe/modeling_qwen4_moe.py`，行号对应服务器版本 `f8da83e`。右侧链接指向 Transformers v5.26.0 的对应模块。

| 想看什么 | FSDPTurbo 行号 | Transformers |
|---|---:|---|
| 像素如何投影 | 2142–2159 | [VisionPatchEmbed](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1774) |
| QKV、RoPE 和分段注意力 | 2178–2285 | [VisionAttention](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1824) |
| 两次残差相加 | 2288–2315 | [VisionBlock](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1907) |
| 网格、位置编码和 27 层循环 | 2360–2405 | [VisionModel](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1938) |
| 四块合成一个向量 | 2162–2175 | [VisionPatchMerger](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1794) |
| 视觉向量填回文本序列 | 2587–2650、2750–2765 | [Qwen4MoeModel](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L2037) |

**验证范围**。在服务器环境中实际运行了 `Qwen3VLPlugin`、权重目录的处理器和 tokenizer 特殊 ID 查询。图片和合成视频帧均得到 FP32 的 `[256,1536]`，网格分别为 `[[1,16,16]]`、`[[4,8,8]]`。视频的占位符数及 `cu_seqlens` 已核对。ViT 内部形状根据模型配置和源码推算。
