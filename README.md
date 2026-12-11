# Lab5 LM 计算机系统结构实验

BPE 分词器 → Transformer 语言模型 → 资源核算 → 调参与结构消融 → 文本生成

## 目录

| 路径 | 内容 |
| --- | --- |
| `cs336_basics/` | `train_bpe.py`、`tokenizer.py`、`model.py`、`optimizer.py`、`training.py`、`generation.py`、`checkpoint.py` |
| `scripts/` | 词表训练、语料编码、LM 训练、生成、核算 |
| `scripts/hyperparams_tuning/` | 单 batch 过拟合、lr × bs 网格、warmup |
| `scripts/ablation/` | 结构消融：RMSNorm / RoPE / post-norm / 门控 |
| `runs/` | 词表（10k / 32k）、编码后 npy、训练产物（`config.json`、`ckpt/`） |
| `tests/` | cs336 assignment1提供的测试文件，按照要求对adapters.py做了修改 | 

`data/`、`runs/` 已写入 `.gitignore`，需自行准备。

## 复现

脚本按模块运行：

```bash
# 1. 训练 BPE 词表
uv run python -m scripts.train_bpe_tinystories     # V=10000, 186 s, 0.18 GB
uv run python -m scripts.train_bpe_expts_owt       # V=32000, 8933 s, 6 GB

# 2. 编码语料，uint16 存 npy
uv run python -m scripts.encode_save

# 3. 训练 LM
uv run python -m scripts.train_lm_tinystories
uv run python -m scripts.train_lm_owt

# 4. 生成
uv run python -m scripts.generate_text \
  --model-config-path runs/<run>/config.json \
  --tokenizer-dir runs/TinyStoriesV2-GPT4-train--10000 \
  --ckpt-path runs/<run>/ckpt/best.pt \
  --input-path <prompt.txt> --temperature 0.8 --threshold 0.9

# 5. 资源核算
uv run python -m scripts.transformer_accounting    # 参数量 / FLOPs
uv run python -m scripts.adamw_accounting          # 峰值显存 / 最大 batch
uv run python -m scripts.SGD_example               # lr 影响
```

调参与消融：

```bash
uv run python -m scripts.hyperparams_tuning.overfit_minibatch
uv run python -m scripts.hyperparams_tuning.lr_tune
uv run python -m scripts.hyperparams_tuning.batchsize_tune
uv run python -m scripts.hyperparams_tuning.warmup_ablation
uv run python -m scripts.ablation.ablation --ablation-option {normal,nonorm,nope,postnorm,silu}
```
*** 

## 测试

```bash
uv run pytest tests/       # 47 passed, 2 skipped in 10.11s
```

| 文件 | 用例 | 通过 | 跳过 |
| --- | --- | --- | --- |
| `test_data.py` | 1 | 1 | 0 |
| `test_model.py` | 13 | 13 | 0 |
| `test_nn_utils.py` | 3 | 3 | 0 |
| `test_optimizer.py` | 2 | 2 | 0 |
| `test_serialization.py` | 1 | 1 | 0 |
| `test_tokenizer.py` | 25 | 23 | 2 |
| `test_train_bpe.py` | 4 | 4 | 0 |
| **合计** | **49** | **47** | **2** |

该测试在本地完成。跳过的是 `test_encode_iterable_memory_usage` 与 `test_encode_memory_usage`：`rlimit` 在 Windows 上不可靠（`tests/test_tokenizer.py:416,431` 的 `skipif` 直接触发），与代码实现无关。

## 题目与代码对照

书面回答在报告中给出。需要代码交付的题目如下：

| 题目 | 交付 | 位置 |
| --- | --- | --- |
| unicode1 / unicode2 | 书面 | report §2 |
| `train_bpe` | 代码 | `cs336_basics/train_bpe.py:113` `train_BPETokenizer`；分块版 `:189`，合并主循环 `:54` |
| `train_bpe_tinystories` | 代码 + 书面 | `scripts/train_bpe_tinystories.py`；report §3.1 |
| `train_bpe_expts_owt` | 代码 + 书面 | `scripts/train_bpe_expts_owt.py`；report §3.1 |
| `tokenizer` | 代码 | `cs336_basics/tokenizer.py:6` `BPETokenizer` |
| `tokenizer_experiments` | 代码 + 书面 | 压缩比 `scripts/sample_encode.py`，uint16 落盘 `scripts/encode_save.py`；report §3.2–3.3 |
| `linear` | 代码 | `cs336_basics/model.py:12` |
| `embedding` | 代码 | `model.py:29` |
| `rmsnorm` | 代码 | `model.py:45` |
| `positionwise_feedforward` | 代码 | `model.py:56` `SwiGLU` / `:69` `SiLU` |
| `rope` | 代码 | `model.py:79` |
| `softmax` | 代码 | `cs336_basics/nn_utils.py:3` |
| `scaled_dot_product_attention` | 代码 | `model.py:102` |
| `multihead_self_attention` | 代码 | `model.py:110` |
| `transformer_block` | 代码 | `model.py:149` |
| `transformer_lm` | 代码 | `model.py:181` |
| `transformer_accounting` | 代码 + 书面 | `scripts/transformer_accounting.py`；report §4.1 |
| `cross_entropy` | 代码 | `nn_utils.py:10` |
| `learning_rate_tuning` | 代码 + 书面 | `optimizer.py:7` `SGD` + `scripts/SGD_example.py`；report §6.1 |
| `adamw` | 代码 | `optimizer.py:30` |
| `adamw_accounting` | 代码 + 书面 | `scripts/adamw_accounting.py`；report §4.2 |
| `learning_rate_schedule` | 代码 | `optimizer.py:78` `lr_cosine_schedule` |
| `gradient_clipping` | 代码 | `optimizer.py:86` |
| `data_loading` | 代码 | `cs336_basics/data.py:5` `get_batch` |
| `checkpointing` | 代码 | `cs336_basics/checkpoint.py:5` `save_checkpoint` / `:18` `load_checkpoint` |
| `training_together` | 代码 | `cs336_basics/training.py:64` `train_wrapper`；入口 `scripts/train_lm_{tinystories,owt}.py` |
| `decoding` | 代码 | `cs336_basics/generation.py:6` `top_p_sample` / `:26` `generate_text`；入口 `scripts/generate_text.py` |
| `experiment_log` | 代码 + 书面 | `training_runs.txt`（全量命令与输出）、`tuning_decisions.txt`（选优汇总）、`training_utils.py:125` `append_log` |
| 单 batch 过拟合 | 代码 + 书面 | `scripts/hyperparams_tuning/overfit_minibatch.py`；report §5 |
| `learning_rate` | 代码 + 书面 | `scripts/hyperparams_tuning/lr_tune.py`；report §6.2 |
| `batch_size_experiment` | 代码 + 书面 | `scripts/hyperparams_tuning/batchsize_tune.py`；report §6.2 |
| `generate` | 代码 + 书面 | `scripts/generate_text.py`；样例 `report/generation_samples.tex`；report §9 |
| `layer_norm_ablation` | 代码 + 书面 | `scripts/ablation/ablation.py --ablation-option nonorm`；report §7 |
| `pre_norm_ablation` | 代码 + 书面 | 同上 `postnorm`；report §7 |
| `no_pos_emb` | 代码 + 书面 | 同上 `nope`；report §7 |
| `swiglu_ablation` | 代码 + 书面 | 同上 `silu`；report §7 |
| `main_experiment` | 代码 + 书面 | `scripts/train_lm_owt.py`；report §8 |