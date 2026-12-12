# Cranfield 工业时间序列异常检测

## 项目介绍

本项目使用 [Cranfield Multiphase Flow Facility 数据](MultiphaseFlowFacilitydataset/CVACaseStudy/)开展工业时间序列异常检测与故障诊断。在相同的三折划分下比较随机森林、PCA 和孤立森林，并分析训练样本量与滑窗特征对检测效果的影响。此外，项目还加入了用于复核可疑片段的异常检测智能体。

数据以 1 Hz 采样，共 **3 段正常实验、16 段故障实验、126,330 个采样点**。16 段故障实验包含 **19 个标注事件**，覆盖六类故障。主要结果使用相同的三折整段划分和 **24,876 个有效测试窗口**，事件级评估使用原始故障边界。

## 目录说明

```text
cranfield-anomaly-detection/
├── README.md                             # 项目说明和实验复现命令
├── .gitignore                            # Git 忽略规则
├── requirements.txt                      # Python 依赖
├── MultiphaseFlowFacilitydataset/        # Cranfield 原始数据、基准论文和许可
│   └── CVACaseStudy/                     # Training.mat 与 FaultyCase1.mat 至 FaultyCase6.mat
├── src/                                  # 实验入口和模型代码
│   ├── prepare_data.py                   # 数据读取、标注、三折划分和核查图
│   ├── features.py                       # 归一化与滑窗特征提取
│   ├── figures.py                        # 汇总实验结果并生成报告配图
│   ├── long_tail.py                      # 异常样本比例与类别权重实验
│   ├── operating_state.py                # 本地工况模型与 PT417 补充告警
│   ├── agent_replay.py                   # 智能体回放和结果复评
│   └── models/                           # 检测与诊断模型
│       ├── experiment.py                 # 共享的阈值校准、评估和导出流程
│       ├── random_forest.py              # 有监督随机森林二分类
│       ├── pca.py                        # 无监督 PCA 重构检测
│       ├── isolation_forest.py           # 无监督孤立森林
│       └── fault_classifier.py           # 六类故障诊断
├── cranfield_agent/                      # 智能体扩展
│   ├── agent.py                          # 工具调用与诊断结论校验
│   ├── tools.py                          # 查询分数、波形和分类候选的工具
│   ├── replay.py                         # 回放与窗口、事件指标
│   └── tests/                            # 智能体单元测试
├── tests/                                # 仓库集成测试
└── outputs/                              # 实验生成的结果
    ├── prepared/                         # 预处理结果、标签和核查图
    ├── features/                         # 各折训练、校准与测试特征
    ├── pca/                              # PCA 的模型、预测与指标
    ├── isolation_forest/                 # 孤立森林的模型、预测与指标
    ├── random_forest/                    # 随机森林的模型、预测与指标
    ├── long_tail/                        # 长尾实验结果
    ├── fault_classifier/                 # 六分类结果及混淆矩阵
    ├── agent/                            # 智能体回放与复评结果
    └── figures/                          # 报告用 PNG 配图
```

## 任务内容

### 2.1 数据预处理


| 课程要求           | 本项目实现                                                                                                                                                        |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 数据归一化         | 每折用该折的正常拟合段计算各通道的均值与标准差，再变换该折的拟合、校准和测试信号。                                                                                |
| 数据标注           | 根据各故障文件的 `EvoFault` 记录生成逐点标签，正常为 `0`、异常为 `1`，故障退出后的恢复缓冲标为 `-1`。事件起止和论文边界差异记录在 `outputs/prepared/events.csv`。 |
| 训练集与测试集划分 | 使用全部 19 段实验，按整段运行分成 A、B、C 三折。每折各有正常拟合、正常校准和正常测试段。主实验使用前 23 个通道，第 24 通道 PT417 保留用于 F6 补充告警。          |
| 滑窗与样本口径     | 窗长 30 秒，步长 5 秒。纯正常、纯异常窗口用于训练或窗口级评估。混合及含恢复期窗口保留给连续回放。归一化与特征提取保留原始波动。                                   |

三折共有 **25,166 个外层测试窗口**，其中正常 **12,665** 个、异常 **12,211** 个、混合或含恢复期 **290** 个。相邻窗口共享 25 秒数据，报告样本数时区分窗口、事件和实验段。

### 2.2 算法实践与比较


| 课程要求                             | 本项目实现及结果位置                                                                                                                              |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| 数据可视化分析                       | `outputs/prepared/plots/` 有正常运行、间歇段塞流等波形及标签核查图。各检测器的 `plots/` 对照异常分数、阈值和真实事件。                            |
| 1 个有监督检测方法                   | 随机森林二分类使用训练折的正常窗和异常窗，异常类概率作为分数。                                                                                    |
| 2 个无监督检测方法                   | PCA 用正常拟合窗建立低维表示，以标准化特征的重构平方误差和作为分数。孤立森林也只拟合正常窗，以 `-score_samples` 作为分数。                        |
| 准确率、Precision、Recall 与结果分析 | 三种方法均用各折正常校准分数的第 99 百分位设阈值，分数超过阈值判异常。对同一批有效测试窗报告准确率、Precision、Recall、F1、误报率与分故障召回率。 |
| 长尾数据影响                         | 固定正常训练窗和外层测试窗，按故障类和实验段抽取连续异常窗口块，保留 100%、50%、25%。50% 和 25% 各用 3 个种子，在相同采样上对照类别权重开关。     |

主实验使用 **115 维滑窗特征**，各折以合并后的外层测试窗口计数汇总结果。


| 模型     | Accuracy | Precision | Recall |     F1 | 正常窗口误报率 |
| ---------- | ---------: | ----------: | -------: | -------: | ---------------: |
| PCA      |   62.94% |    63.19% | 58.69% | 60.86% |         32.96% |
| 孤立森林 |   56.42% |    81.66% | 14.48% | 24.60% |          3.13% |
| 随机森林 |   69.85% |    92.51% | 41.99% | 57.76% |          3.28% |

PCA 的总体召回率最高，随机森林的精确率最高。正常校准阈值在不同实验段上的表现差异明显，例如 PCA 在 C 折校准段的误报率约 1%，测试误报率达到 **92.99%**，纯正常的 `T3` 有 **2,635 个窗口全部告警**。

长尾实验中，固定开启类别权重，异常训练窗从 100% 减到 50%、25% 后，总召回率从 **41.99%** 降到 **35.39%**、**30.47%**。在 25% 档关闭权重，总召回率回到 **41.22%**，正常窗口误报率由 **2.03%** 增至 **3.20%**。50% 和 25% 的百分比结果均为三种子的均值。分故障召回及波动见 [长尾实验输出](outputs/long_tail/stats/)。

<a id="agent"></a>

### 加分扩展


| 扩展方向             | 本项目实现                                                                                                                                  |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| 特征工程与消融       | 对照 23 维末点值 `last` 和 115 维滑窗统计 `stats`。后者保留末点值，并增加均值、标准差、极差及斜率。两组各自拟合并校准，外层测试窗保持一致。 |
| 六类故障诊断         | 各折用训练侧的纯异常窗拟合六分类随机森林。先评估已知异常窗上的分类，再将分类接到二分类检测的首次告警。                                      |
| 工业异常检测难点分析 | 对照正常工况变化引发的误报、异常训练样本缩减、F5 压力振荡与 F6 专用压力信号，以及窗口指标与事件诊断的差异。                                 |
| 异常检测智能体       | 结合检测分数、传感器波形和分类候选复核可疑片段，并与本地告警规则对照。                                                                      |

**特征消融。** PCA 的 F1 从 **59.66%** 升至 **60.86%**，对 F5 段塞流的召回率从 **46.60%** 升至 **80.86%**。孤立森林的 F1 从 **50.13%** 降至 **24.60%**，随机森林从 **62.04%** 降至 **57.76%**。窗口内波动有助于部分故障的识别，整体收益随模型和故障变化。

**六类诊断。** 在 **12,211 个纯异常测试窗**上，准确率 **65.97%**，Macro-F1 **58.45%**。接到二分类随机森林后，19 个真实事件中检出 **13** 个，最终诊断正确 **8** 个。首次告警的前两名分类分数之差小于 0.15 时，类型记为待确认。C 折只有 F1–F4，单折 Macro-F1 基于有真实测试样本的类别。详见 [混淆矩阵](outputs/fault_classifier/stats/confusion_matrix.png) 与 [事件诊断](outputs/fault_classifier/stats/event_diagnoses.csv)。

## 复现指令

在仓库根目录用 PowerShell 执行。已用 Python 3.13 和 [requirements.txt](requirements.txt) 中的 scikit-learn 版本验证。虚拟环境激活后安装依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 基础实验与六类诊断

```powershell
python src/prepare_data.py
python src/features.py
python src/models/pca.py
python src/models/isolation_forest.py
python src/models/random_forest.py
python src/models/fault_classifier.py
```

### 长尾和特征消融

```powershell
python src/long_tail.py
python src/models/pca.py --feature-set last
python src/models/isolation_forest.py --feature-set last
python src/models/random_forest.py --feature-set last
```

用 `outputs/long_tail/stats/summary.csv` 和 `fault_recall_summary.csv` 查看长尾汇总。特征消融比较每个模型的 `last/metrics.csv` 和 `stats/metrics.csv`。

### 智能体扩展（可选）

基础实验跑完后可做离线回放。若要复评已保存的结果，请把同一次运行的 `windows.jsonl` 和 `summary.json` 放在同一目录。离线回放和日志复评均无需 API Key。

报告第 5.2 节和图 5-3 采用[离线复算结果](outputs/agent/cached/summary.json)，事件指标按原始故障与恢复区间计算。[原始回放目录](outputs/agent/v8-smoke/)保存同一次运行的 `windows.jsonl` 和 `summary.json`，供离线复算使用。

```powershell
python src/agent_replay.py --offline --output-dir outputs/agent/offline

$logPath = Read-Host "输入 windows.jsonl 的路径"
python src/agent_replay.py --replay-log "$logPath" --output-dir outputs/agent/cached
```

在线试跑需设置 `DEEPSEEK_API_KEY`，下例最多复核 20 个候选片段。全量运行用 `--all-unreviewed` 替换 `--api-episode-budget 20`。

```powershell
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
python src/agent_replay.py --api-episode-budget 20 --output-dir outputs/agent/online
```

### 报告配图

完成实验后运行 `python src/figures.py`，将检测性能对比、长尾分析及 T3、F5、F6 案例生成 PNG，保存到 `outputs/figures/`。智能体结果图使用已保存的复评结果。

### 自动化测试

```powershell
python -m unittest discover -s cranfield_agent/tests -v
python -m unittest discover -s tests -v
```
