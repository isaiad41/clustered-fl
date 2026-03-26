# 实验状态报告 - 2026-02-09 00:48

## 🎯 当前运行状态

**GPU**: 6% 利用率, 2706MB 显存, 103W 功耗
**运行实验数**: 5个

---

## ✅ 运行中的实验

### 1. Challenging实验 (alpha=0.01, hidden=256, 3 steps, 50 rounds)

| 实验 | PID | 状态 | 预期完成时间 |
|------|-----|------|------------|
| challenging_pe | 27044 | ✅ Running (Round 1+) | ~01:15 |
| challenging_hybrid | 27045 | ✅ Running (Round 1+) | ~01:15 |
| challenging_ma | 27758 | ✅ Running (启动中) | ~01:20 |
| challenging_fedavg | 27824 | ✅ Running (启动中) | ~01:20 |

**预期结果**: FedAvg 70-75%, Hybrid 78-82%, Gap 7-10%

### 2. 长期实验 (alpha=0.1, hidden=4096, 10 steps, 200 rounds)

| 实验 | PID | 进度 | 当前准确率 | 预期完成 |
|------|-----|------|-----------|----------|
| pe_200 | 25575 | 111/200 | 89.12% | ~02:30 |

---

## 🔧 已修复的问题

### 问题1: challenging_hybrid配置错误
**错误**: `KeyError: 'Non-existent config key: aggregator.hybrid_alpha'`
**原因**: 使用了错误的参数名
**修复**:
- `robust_rule: hybrid` → `robust_rule: hybrid_ma_pe`
- `hybrid_alpha: 0.5` → `pe_ma_alpha: 0.5`

### 问题2: 配置文件命名不一致
**错误**: `challenging_fedavg_femnist.yaml` 不存在
**修复**: 从 `challenging_baseline_fedavg_femnist.yaml` 复制

### 问题3: MA和FedAvg实验卡在初始化
**原因**: 可能是内存或进程冲突
**修复**: 重新启动实验

---

## 📊 预期时间线

- **00:48**: 所有实验已启动
- **01:15**: challenging_pe 和 challenging_hybrid 预计完成
- **01:20**: challenging_ma 和 challenging_fedavg 预计完成
- **02:30**: pe_200 预计完成

---

## 🎯 下一步行动

1. ⏰ 01:20 - 检查challenging实验结果
2. ⏰ 02:30 - 收集pe_200结果
3. 📊 生成对比图表
4. 📝 分析Gap是否达到预期7-10%
5. 🚀 规划Suite 1完整实验

---

**生成时间**: 2026-02-09 00:48
**GPU利用率**: 6%
**活跃实验**: 5/5
