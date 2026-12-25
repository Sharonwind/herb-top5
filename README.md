# 基于处方原型学习与双侧邻域校正的中药推荐

WEB 搜索与推荐系统导论课程项目。这里保留平台最高分版本的训练、验证和预测代码。数据读取与提交格式沿用课程基线。仓库不包含竞赛数据、模型权重或预测文件。

## 准备环境

验证环境为 Linux x86-64、Python 3.12.2、NumPy 1.26.4 和 PyTorch 2.5.1，使用 CPU。进入仓库，在独立的 Python 环境中执行

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
```

将课程官方文件按以下结构放在仓库根目录，或在每条命令末尾附加 `--root /path/to/official` 指向包含这两个目录的路径。

```text
data/
  items.csv
  symptoms.csv
  train_interactions.csv
  user_features.csv
  test.csv
features/
  symptom_bge.npz
```

## 复现

```bash
python run.py grouped_random
python run.py ordered_tail
python run.py test --out supported_four_half.csv
```

每条命令独立训练。前两条按病例分组随机留出和按编号尾段留出，隔离症状与处方完全相同的重复病例，按完整处方计算逐用户宏平均 F1@5。第三条用全部训练标签预测 6,753 人，会覆盖指定输出路径，请使用空闲文件名。

| 验证方式 | 用户数 | 本地 F1@5 |
|---|---:|---:|
| grouped_random | 5,403 | 0.24060535930872146 |
| ordered_tail | 5,402 | 0.23827100333143778 |

平台历史实测 F1@5 为 **0.19242706211567284**。测试标签由平台保管。原始提交文件的 SHA-256 为 `810dc701a156f3eb54c192279261fba797cc8c039352759e8e13b76dc3674dd6`。程序会打印输出文件摘要。不同平台的数值计算和换行符可能影响摘要。

## 方法与边界

- `retrieval.py` 读取官方文件、划分数据、交叉拟合并生成每组症状的 24 个候选。
- `ranking.py` 实现处方原型、症状归因、处方补全、训练区段去偏和邻域残差估计。
- `run.py` 实现分支选择。某一症状在左右各四个编号内均有支持时，在基础排序上加入一半邻域残差。其余病例按单症状和多症状分别排序。

随机种子为 2026。预测时需要整批可见症状及原始用户编号，邻域特征不读取待预测用户的处方。用户编号不代表已知就诊时间。该项目用于课程离线推荐评测。
