# Hybrid MA+PE 聚合器详细说明

## 核心概念

Hybrid aggregator 结合了两种评估方法来计算client模型的聚合权重：

### 公式
```
weight_i = α × PE_score_i + (1-α) × MA_score_i
```

其中：
- **α = 0.5** (配置中的 `pe_ma_alpha`)
- **PE_score**: 基于合成数据的评估分数
- **MA_score**: 基于互评排名的分数

---

## 1. MA (Mutual Assessment) - 互相评估

### 工作原理

**核心思想**: 让clients互相评估对方的模型，通过排名投票确定模型质量。

#### 步骤（当前实现）

1. **服务器端模拟评估** (简化版)：
   ```python
   def _compute_ma_ranks(models):
       # 在真实FL中，每个client会：
       # 1. 收到其他client的模型
       # 2. 在自己的本地测试集上评估这些模型
       # 3. 发送排名向量给服务器

       # 当前简化实现：服务器端模拟
       scores = _simulate_cross_evaluation(models)
       ranks = np.argsort(-scores).argsort() + 1
       return ranks  # [num_models, num_evaluators]
   ```

2. **排名转权重**：
   ```python
   def _ranks_to_weights(ranks):
       # 归一化排名分数
       avg_ranks = ranks.mean(axis=1)  # 每个模型的平均排名

       if rank_method == 'normalized_rank':
           # 排名越小(越好) → 权重越大
           weights = 1.0 / avg_ranks
           weights = weights / weights.sum()

       return weights
   ```

#### 示例

假设有3个client模型，互相评估后的排名矩阵：
```
Rank Matrix (行=被评估模型, 列=评估者):
Client 1: [1, 2, 1]  → 平均排名 1.33
Client 2: [2, 1, 3]  → 平均排名 2.00
Client 3: [3, 3, 2]  → 平均排名 2.67

MA权重:
Client 1: 1/1.33 = 0.75 → 归一化后 = 0.48
Client 2: 1/2.00 = 0.50 → 归一化后 = 0.32
Client 3: 1/2.67 = 0.37 → 归一化后 = 0.20
```

#### 当前实现的简化

**代码中的占位逻辑** ([ma_based_aggregator.py:136](clustered-fl/federatedscope/core/aggregators/ma_based_aggregator.py:136)):
```python
def _evaluate_models_on_data(models, eval_data):
    # TODO: Implement actual model evaluation
    # For now, use placeholder scores based on sample size
    scores[i] = sample_size / sum(all_sample_sizes)
    return scores
```

**这意味着当前MA实际上退化为按样本数加权！** 这就是为什么MA实验快速完成的原因。

#### 真实实现应该做什么

1. 加载每个client的模型参数到内存
2. 在评估数据集上运行前向传播
3. 计算准确率/损失
4. 根据结果排名

---

## 2. PE (Private Evolution) - 合成数据评估

### 工作原理

**核心思想**: 使用隐私保护的合成公开数据集评估所有模型，作为全局质量锚点。

#### 步骤

1. **加载合成数据集**：
   ```python
   def _load_synthetic_dataset():
       # 当前使用: data/synthetic/femnist_dummy/
       # 格式: ImageFolder (class_0/, class_1/, ..., class_9/)
       # 内容: 每个类100张随机28x28灰度图

       from torchvision.datasets import ImageFolder
       dataset = ImageFolder(pe_data_path, transform=transforms)
       dataloader = DataLoader(dataset, batch_size=64)
       return dataloader
   ```

2. **评估每个模型**：
   ```python
   def _evaluate_on_synthetic_data(models):
       scores = []
       for model_params in models:
           # 1. 加载模型参数
           model.load_state_dict(model_params)
           model.eval()

           # 2. 在合成数据上评估
           correct = 0
           total = 0
           for X_syn, y_syn in synthetic_dataloader:
               outputs = model(X_syn)
               correct += (outputs.argmax(1) == y_syn).sum()
               total += len(y_syn)

           # 3. 计算准确率
           scores.append(correct / total)

       return scores
   ```

3. **分数转权重**：
   ```python
   def _scores_to_weights(scores):
       # Softmax with temperature
       scores = np.array(scores)
       exp_scores = np.exp(scores / temperature)
       weights = exp_scores / exp_scores.sum()
       return weights
   ```

#### 示例

假设3个模型在合成数据上的准确率：
```
Client 1: 85% accuracy
Client 2: 78% accuracy
Client 3: 91% accuracy

使用 temperature=1.0 的 softmax:
exp_scores = [exp(0.85), exp(0.78), exp(0.91)]
            = [2.34, 2.18, 2.48]

PE权重:
Client 1: 2.34 / (2.34+2.18+2.48) = 0.33
Client 2: 2.18 / 7.00 = 0.31
Client 3: 2.48 / 7.00 = 0.35
```

#### 当前实现的问题

**使用的是 dummy data** ([EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md:95)):
- 随机生成的噪声图片
- 没有真实的FEMNIST字符特征
- 导致PE评估不准确

---

## 3. Hybrid 组合逻辑

### 加权组合模式 (`hybrid_mode: weighted`)

**当前使用的模式**，代码在 [hybrid_ma_pe_aggregator.py:188](clustered-fl/federatedscope/core/aggregators/hybrid_ma_pe_aggregator.py:188)：

```python
def _weighted_combination(ma_info, pe_info, alpha):
    ma_weights = ma_info['weights']  # 来自MA
    pe_weights = pe_info['weights']  # 来自PE

    # α = 0.5 (配置文件中设置)
    combined = 0.5 * pe_weights + 0.5 * ma_weights

    # 归一化
    combined = combined / combined.sum()
    return combined
```

### 具体执行流程

以3个client为例，在第N轮聚合时：

#### 输入
```
models = [
    (sample_size_1, model_params_1),
    (sample_size_2, model_params_2),
    (sample_size_3, model_params_3)
]
```

#### Step 1: 计算MA权重
```python
ma_scores = _simulate_cross_evaluation(models)
# 当前简化版: [0.33, 0.40, 0.27] (基于sample_size比例)

ma_ranks = compute_ranks(ma_scores)
# 例如: Client 2最好 → rank=1
#      Client 1中等 → rank=2
#      Client 3最差 → rank=3

ma_weights = normalize(1.0 / ma_ranks)
# [1/2, 1/1, 1/3] = [0.50, 1.00, 0.33]
# 归一化: [0.27, 0.55, 0.18]
```

#### Step 2: 计算PE权重
```python
pe_scores = []
for model in models:
    load_model(model)
    acc = evaluate_on_synthetic_data()
    pe_scores.append(acc)

# 例如在dummy data上的准确率:
# [0.82, 0.79, 0.85]

pe_weights = softmax(pe_scores, temperature=1.0)
# [0.33, 0.31, 0.36]
```

#### Step 3: 组合权重 (α=0.5)
```python
combined_weights = 0.5 * [0.27, 0.55, 0.18] + 0.5 * [0.33, 0.31, 0.36]
                 = [0.30, 0.43, 0.27]
```

#### Step 4: 加权聚合
```python
global_model = 0.30 * model_1 + 0.43 * model_2 + 0.27 * model_3
```

---

## 当前实现的问题与限制

### 1. MA 未真正实现

**问题**: 代码中使用占位逻辑，实际上是按样本数加权

**证据**: [ma_based_aggregator.py:136](clustered-fl/federatedscope/core/aggregators/ma_based_aggregator.py:136)
```python
# TODO: Implement actual model evaluation
# For now, use placeholder scores based on sample size
scores[i] = sample_size / (np.sum([m[0] for m in models]))
```

**影响**:
- MA权重 ≈ FedAvg权重
- 没有发挥互评的优势
- Hybrid退化为 `0.5×FedAvg + 0.5×PE`

### 2. PE 使用随机数据

**问题**: `data/synthetic/femnist_dummy/` 是随机噪声图片

**影响**:
- PE评估不准确
- 所有模型在dummy data上表现相似
- PE权重接近均匀分布

### 3. 评估开销大

每轮聚合时：
```
MA评估: 10 models × 10 evaluators = 100次前向传播
PE评估: 10 models × synthetic_data_size = 10×1000样本
总计: 需要大量GPU计算
```

**这就是GPU利用率低的原因**: 大部分时间在CPU上做数据处理和通信模拟，GPU只在评估时使用。

---

## GPU利用率低的根本原因

### 当前瓶颈分析

1. **Standalone模式串行训练**:
   ```python
   for client_id in sampled_clients:
       model = train_locally(client_id)  # 一个一个训练
       send_to_server(model)
   ```
   - 10个clients串行训练，每个占用GPU 1-2分钟
   - 聚合时评估又占用时间
   - **总GPU利用率低是因为时间分散**

2. **数据加载在CPU**:
   - FEMNIST数据预处理在CPU
   - 87个clients的数据分割和采样都是CPU操作
   - 只有模型前向/反向传播用GPU

3. **Batch size相对模型不够大**:
   - Batch=128，模型hidden=4096
   - 每个batch处理很快，然后又是CPU操作
   - **GPU空闲时间多**

---

## 优化建议

### 方案1: 并行训练多个实验 ✅ **推荐**

**停止Hybrid，同时运行多个实验**:

```bash
# 杀掉当前进程
ssh -p 50319 root@ksai.scnet.cn "kill 20616"

# 并行运行 FedAvg, MA, PE (不跑Hybrid)
ssh -p 50319 root@ksai.scnet.cn "cd /root/private_data/PE-FL/clustered-fl && \
  nohup bash -c 'python federatedscope/main.py --cfg scripts/pe_ma_experiments/baseline_fedavg_femnist.yaml outdir exp_out/fedavg_full > exp_out/fedavg_full.log 2>&1 & \
  python federatedscope/main.py --cfg scripts/pe_ma_experiments/ma_femnist.yaml outdir exp_out/ma_full > exp_out/ma_full.log 2>&1 & \
  python federatedscope/main.py --cfg scripts/pe_ma_experiments/pe_femnist.yaml outdir exp_out/pe_full > exp_out/pe_full.log 2>&1' &"
```

**预期效果**:
- GPU利用率: 20% → **60-80%**
- 3个实验同时跑，时间缩短2/3
- 46GB显存足够 (每个实验~2GB)

### 方案2: 继续让Hybrid跑完，然后分析

如果想要Hybrid的完整结果（还需2-3小时），可以：
1. 让它继续跑
2. 完成后拉取结果
3. 分析Hybrid是否真的比单独的MA/PE更好

### 方案3: 修复MA和PE实现 (长期)

1. **修复MA真实评估**:
   - 实现真正的模型加载和评估
   - 在server的held-out data上评估所有模型

2. **替换PE dummy data**:
   - 使用DDPM生成真实FEMNIST合成数据
   - 或使用预训练GAN

3. **启用DDP多GPU训练**:
   - 配置 `federate.mode: distributed_dp`
   - 多GPU并行训练clients

---

## 建议决策

### 如果目标是快速验证结果
→ **方案1**: 停Hybrid，并行跑3个实验

### 如果目标是完整的Hybrid数据
→ **方案2**: 让Hybrid继续跑

### 如果目标是发论文
→ **方案3**: 修复实现，重新跑完整实验

---

## 总结

### Hybrid当前做了什么
```
Hybrid = 50% × (样本数加权) + 50% × (随机数据评估)
       ≈ 50% × FedAvg + 50% × 近似均匀分布
       ≈ 稍微调整了FedAvg权重
```

### 理论上应该做什么
```
Hybrid = 50% × (真实互评排名) + 50% × (真实合成数据评估)
       = 结合跨分布泛化能力 + 隐私保护全局锚点
       = 在Non-IID场景下显著优于FedAvg
```

### GPU利用率低的原因
- Standalone模式串行训练
- CPU密集的数据处理
- GPU只在训练/评估时使用，其他时间空闲

**想提高GPU利用率 → 并行运行多个实验！**
