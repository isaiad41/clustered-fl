# PE-FL实验运行指南

## 实验状态

**✅ 所有问题已解决，实验成功运行中！**

- **服务器**: root@ksai.scnet.cn:50319
- **GPU**: NVIDIA L20 46GB (CUDA 11.8)
- **当前运行**: PE experiment (Round 19/30)
- **预计完成时间**: ~30-45分钟（4个实验顺序执行）

---

## 监控实验

### 方法1: 使用监控脚本（推荐）

实时监控服务器状态：

```bash
bash scripts/monitor_remote.sh 10  # 每10秒更新一次
```

显示内容：
- 运行进程
- GPU状态（显存、利用率、温度）
- 实验日志
- 输出目录
- 磁盘使用

### 方法2: 手动检查

```bash
# 检查进程
ssh -p 50319 root@ksai.scnet.cn "ps aux | grep federatedscope | grep -v grep"

# 查看GPU
ssh -p 50319 root@ksai.scnet.cn "nvidia-smi"

# 查看日志
ssh -p 50319 root@ksai.scnet.cn "cd /root/private_data/PE-FL/clustered-fl && tail -50 exp_out/final_run_v2.log"
```

---

## 拉取实验结果

实验完成后，从服务器拉取结果到本地：

```bash
bash scripts/sync_to_server.sh pull
```

结果位置：`clustered-fl/exp_out/`

---

## 实验配置

### 当前设置（快速测试）

- **Clients**: 5
- **Rounds**: 30
- **Subsample**: 0.01 (~17 clients)
- **Dataset**: FEMNIST with LDA α=0.1

### 正式实验（修改后运行）

编辑配置文件：`clustered-fl/scripts/pe_ma_experiments/*.yaml`

```yaml
federate:
  client_num: 10          # 增加到10
  total_round_num: 100    # 增加到100

data:
  subsample: 0.05         # 增加到0.05 (~87 clients)
```

同步并运行：
```bash
bash scripts/sync_to_server.sh push
ssh -p 50319 root@ksai.scnet.cn "cd /root/private_data/PE-FL/clustered-fl && bash run_experiments.sh > exp_out/full_run.log 2>&1 &"
bash scripts/monitor_remote.sh 15
```

---

## 4个实验配置

### 1. FedAvg (Baseline)
- **配置**: `baseline_fedavg_femnist.yaml`
- **聚合**: 标准FedAvg加权平均
- **用途**: 基准对比

### 2. MA (Mutual Assessment)
- **配置**: `ma_femnist.yaml`
- **聚合**: 基于rank的peer evaluation
- **特点**: 不需要synthetic data

### 3. PE (Private Evolution)
- **配置**: `pe_femnist.yaml`
- **聚合**: 使用synthetic data评估
- **数据**: `data/synthetic/femnist_dummy/` (dummy data)

### 4. Hybrid MA+PE
- **配置**: `hybrid_femnist.yaml`
- **聚合**: MA和PE加权组合 (α=0.5)
- **特点**: 结合两种方法优势

---

## 数据管理

### FEMNIST真实数据

已下载并上传到服务器：
- **Raw**: `data/femnist/raw/all_data/` (36 JSON files, 2.9GB)
- **Processed**: `data/femnist/processed/` (1745 tasks)

**重要**: 不要删除processed目录！初次处理需要~20秒，后续加载只需0.5秒。

### Synthetic数据（用于PE/Hybrid）

当前使用dummy data（测试用）：
- **位置**: `data/synthetic/femnist_dummy/`
- **格式**: ImageFolder (10 classes × 100 images)
- **大小**: 28×28 grayscale PNG

**生产环境替换为真实synthetic data**:
```bash
# 方法1: 使用预训练DDPM生成
python scripts/generate_synthetic.py --dataset femnist --num_samples 10000

# 方法2: 下载预生成数据
python scripts/download_synthetic_data.py --dataset femnist --output data/synthetic/
```

---

## 问题诊断

### 实验卡住/初始化慢？

运行profiler：
```bash
ssh -p 50319 root@ksai.scnet.cn "cd /root/private_data/PE-FL/clustered-fl && /opt/conda/bin/python test_data_loading.py"
```

### GPU没有使用？

检查配置：
```yaml
use_gpu: True
device: 0  # GPU ID
```

检查PyTorch CUDA：
```bash
ssh -p 50319 root@ksai.scnet.cn "/opt/conda/bin/python -c 'import torch; print(torch.cuda.is_available())'"
```

### 实验报错？

查看完整错误：
```bash
ssh -p 50319 root@ksai.scnet.cn "cd /root/private_data/PE-FL/clustered-fl && tail -200 exp_out/final_run_v2.log | grep -A 30 'Traceback'"
```

---

## 已解决的问题

✅ **网络超时** - 本地下载后上传
✅ **数据路径错误** - 移动到raw/all_data/
✅ **Processed数据损坏** - 删除重新生成
✅ **缺少transform** - 添加ToTensor和Normalize
✅ **缺少pympler** - 下载安装
✅ **PE synthetic数据格式** - 创建ImageFolder结构
✅ **初始化慢** - 定位为数据预处理，保留processed目录加速
✅ **GPU可用性** - 验证PyTorch + CUDA配置正确

---

## 下一步

### 1. 监控当前实验

```bash
bash scripts/monitor_remote.sh 10
```

等待4个实验完成（预计30-45分钟）

### 2. 拉取结果

```bash
bash scripts/sync_to_server.sh pull
```

### 3. 分析结果

```bash
cd clustered-fl/exp_out
ls -lh  # 查看4个实验目录：fedavg/, ma/, pe/, hybrid/
```

每个目录包含：
- `exp_print.log` - 详细训练日志
- `eval_results.json` - 最终指标
- Checkpoints

### 4. 运行正式实验

修改配置（增加clients和rounds），重新运行：
```bash
# 编辑configs，然后：
bash scripts/sync_to_server.sh push
ssh -p 50319 root@ksai.scnet.cn "cd /root/private_data/PE-FL/clustered-fl && bash run_experiments.sh > exp_out/production_run.log 2>&1 &"
```

---

## 联系方式

- **Project**: PE-FL (Private Evolution + Mutual Assessment)
- **Framework**: FederatedScope v0.3.0
- **Documentation**: `.claude/PROJECT_STATE.md`

实验运行顺利！🚀
