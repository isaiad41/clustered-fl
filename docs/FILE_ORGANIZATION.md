# PE-FL 项目文件组织结构

## 📁 目录结构

```
PE-FL/
├── docs/                           # 📚 文档中心
│   ├── EXPERIMENT_DESIGN_COMPREHENSIVE.md    # 完整实验设计方案
│   ├── WHY_HIGH_ACCURACY_ANALYSIS.md        # 准确率分析
│   ├── 100_ROUND_RESULTS_ANALYSIS.md        # 100轮结果
│   ├── AUTOMATION_STATUS.md                  # 自动化状态
│   ├── PE_FL_FINAL_SETUP.md                 # 最终配置
│   ├── HYBRID_MA_PE_EXPLAINED.md            # Hybrid算法详解
│   └── FILE_ORGANIZATION.md                 # 本文档

├── experiments/                    # 🧪 实验管理
│   ├── configs/                    # 所有实验配置
│   │   ├── suite_1_noniid/         # Suite 1: Non-IID强度实验
│   │   ├── suite_2_model/          # Suite 2: 模型容量实验
│   │   ├── challenging/            # Challenging设置
│   │   └── baseline/               # 基础实验
│   ├── results/                    # 实验原始结果
│   │   ├── json/                   # JSON格式结果
│   │   └── csv/                    # CSV汇总
│   └── logs/                       # 实验日志
│       ├── 100_round/
│       ├── 200_round/
│       └── challenging/

├── analysis/                       # 📊 分析与可视化
│   ├── figures/                    # 生成的图表
│   │   ├── main_paper/             # 主论文图表
│   │   └── appendix/               # 附录图表
│   ├── tables/                     # LaTeX表格
│   ├── scripts/                    # 分析脚本
│   │   ├── collect_results.py
│   │   ├── generate_figures.py
│   │   └── statistical_tests.py
│   └── notebooks/                  # Jupyter分析notebooks

├── paper/                          # 📝 论文相关
│   ├── figures/                    # 最终论文图表
│   ├── tables/                     # 最终论文表格
│   └── drafts/                     # 草稿

├── clustered-fl/                   # 💻 源代码
│   ├── federatedscope/             # FederatedScope框架
│   ├── scripts/                    # 运行脚本
│   ├── data/                       # 数据集
│   └── exp_out/                    # 实验输出

└── README.md                       # 项目README

```

## 🗂️ 文件分类说明

### 1. 文档类 (docs/)
**目的**: 集中管理所有文档，方便查阅

- **实验设计**: `EXPERIMENT_DESIGN_COMPREHENSIVE.md`
  - 7个实验套件详细设计
  - 研究问题定义
  - 可视化策略

- **分析报告**: 
  - `100_ROUND_RESULTS_ANALYSIS.md`: 已完成实验结果
  - `WHY_HIGH_ACCURACY_ANALYSIS.md`: 问题诊断与改进方案
  
- **配置说明**:
  - `PE_FL_FINAL_SETUP.md`: 完整配置文档
  - `HYBRID_MA_PE_EXPLAINED.md`: 算法原理

### 2. 实验类 (experiments/)
**目的**: 组织所有实验配置、结果和日志

#### configs/ - 实验配置管理
```
configs/
├── suite_1_noniid/           # 按实验套件组织
│   ├── s1_iid_fedavg.yaml
│   ├── s1_iid_hybrid.yaml
│   ├── s1_moderate_fedavg.yaml
│   └── ...
├── suite_2_model/
├── challenging/              # 当前运行的challenging实验
└── README.md                 # 配置索引
```

#### results/ - 实验结果
```
results/
├── json/                     # 原始JSON结果
│   └── s1_moderate_hybrid_seed42.json
├── csv/                      # 汇总CSV
│   └── all_experiments.csv
└── summary.md               # 结果总结
```

### 3. 分析类 (analysis/)
**目的**: 数据分析、可视化和统计测试

#### figures/ - 图表生成
```
figures/
├── main_paper/              # 主论文图表
│   ├── fig1_noniid_comparison.pdf
│   ├── fig2_model_capacity.pdf
│   └── fig3_convergence.pdf
└── appendix/                # 附录图表
    ├── figA1_ablation.pdf
    └── figA2_fairness.pdf
```

#### scripts/ - 分析脚本
- `collect_results.py`: 从日志提取结果
- `generate_figures.py`: 生成NIPS级别图表
- `statistical_tests.py`: 统计显著性检验

### 4. 论文类 (paper/)
**目的**: 论文写作相关文件

```
paper/
├── figures/                 # 最终论文图表
├── tables/                  # 最终论文表格
├── drafts/                  # LaTeX草稿
└── camera_ready/            # 最终版本
```

## 📋 文件命名规范

### 实验配置文件
格式: `{suite}_{setting}_{method}.yaml`
示例:
- `s1_moderate_fedavg.yaml`
- `s2_small_hybrid.yaml`
- `challenging_hybrid.yaml`

### 结果文件
格式: `{suite}_{setting}_{method}_seed{N}.json`
示例:
- `s1_extreme_hybrid_seed42.json`
- `s2_tiny_fedavg_seed43.json`

### 图表文件
格式: `fig{N}_{description}.pdf`
示例:
- `fig1_noniid_comparison.pdf`
- `figA1_ablation_study.pdf`

## 🔄 文件迁移计划

### 即将执行的迁移

1. **docs/** - 已创建，迁移现有文档
   ```bash
   # 迁移已完成，文档已整理到docs/
   ```

2. **experiments/configs/** - 整理所有YAML配置
   ```bash
   # 需要从clustered-fl/scripts/pe_ma_experiments/复制并分类
   ```

3. **experiments/results/** - 收集所有实验结果
   ```bash
   # 从服务器同步exp_out/和logs/
   ```

4. **analysis/** - 设置分析环境
   ```bash
   # 复制分析脚本，准备生成图表
   ```

## 📊 当前实验追踪

### 运行中的实验
| 实验组 | 状态 | 进度 | 预计完成 |
|-------|------|------|---------|
| 200轮标准设置 | Running | Round 30+/200 | 01:30 |
| Challenging设置 | Running | Round 5+/50 | 00:30 |

### 已完成的实验
| 实验组 | 结果位置 | 最佳方法 | 准确率 |
|-------|---------|---------|--------|
| 100轮标准设置 | docs/100_ROUND_RESULTS_ANALYSIS.md | Hybrid | 89.12% |

## 🎯 使用指南

### 查找实验配置
```bash
# 查看所有配置
ls experiments/configs/

# 查看特定套件
ls experiments/configs/suite_1_noniid/
```

### 查看实验结果
```bash
# 查看结果总结
cat experiments/results/summary.md

# 查看详细JSON
cat experiments/results/json/s1_extreme_hybrid_seed42.json
```

### 生成图表
```bash
cd analysis/scripts
python generate_figures.py --suite 1 --output ../figures/main_paper/
```

### 阅读文档
```bash
# 实验设计
open docs/EXPERIMENT_DESIGN_COMPREHENSIVE.md

# 结果分析
open docs/100_ROUND_RESULTS_ANALYSIS.md
```

---

**维护者**: Claude Code  
**最后更新**: 2026-02-09 00:15  
**版本**: v1.0
