
✅ 周期性检查功能已添加！

## 使用方法

### 1. 实时监控（推荐）
```bash
python3 scripts/check_experiments.py
```
默认每60秒更新一次，自动显示：
- 每个实验的状态（Waiting/Running/Done）
- 当前轮次进度（如 25/30）
- 测试准确率和Loss
- 准确率可视化进度条
- GPU使用情况

### 2. 快速检查一次
```bash
python3 scripts/check_experiments.py --once
```

### 3. 自定义更新间隔
```bash
python3 scripts/check_experiments.py --interval 30  # 每30秒
```

## 功能特性

✅ **自动解析日志** - 从主日志文件提取进度信息
✅ **彩色状态显示** - 绿色Done/黄色Running/红色Waiting
✅ **进度条可视化** - 准确率显示直观进度条
✅ **GPU监控** - 实时显示显存、利用率、温度
✅ **完成时自动对比** - 显示相对FedAvg的提升百分比
✅ **Ctrl+C安全退出** - 随时中断不影响服务器实验

## 输出示例

```
==========================================================================================
PE-FL Experiment Monitor - 2026-02-08 20:14:51
==========================================================================================

Experiment   Status       Round      Test Acc                            Test Loss   
----------------------------------------------------------------------------------------------------
fedavg       Done         30/30      0.7845  [================....]      1.2341     
ma           Done         30/30      0.8021  [=================-...]     1.1892     
pe           Running      25/30      0.7912  [================-...]      1.2105     
hybrid       Waiting      -          -                                   -           

====================================================================================================
GPU: Memory: 650 MiB | Util: 1 % | Temp: 32C

Experiments in progress...
```

实验完成后自动显示对比：
```
All experiments completed!
Run: bash scripts/sync_to_server.sh pull to download results

Final Results:
  ma          : 0.8021 (+2.2%)
  pe          : 0.7912 (+0.9%)
  hybrid      : 0.8156 (+4.0%)
  fedavg      : 0.7845
```


