# RUS Manual

`train_staged.py` 运行 RU、S、联合微调三个训练阶段，`train.py` 运行联合训练对照。两个入口使用同一个数据加载器，默认从仓库的 `datasets/` 查找文件。可用 `--data-root` 指定整个数据目录，或用 `--data` 指定单个文件或 HAR/mfeat 目录。

| `--dataset` | 默认位置与输入格式 |
| --- | --- |
| `har` | `datasets/HAR/` 或 `datasets/UCI HAR Dataset/`，含 `features.txt` 和官方 `train/`、`test/` 的 `X_*.txt` 与 `y_*.txt` |
| `mfeat` | `datasets/mfeat/`，含 `mfeat-fac`、`mfeat-fou`、`mfeat-kar`、`mfeat-mor`、`mfeat-pix`、`mfeat-zer`，也可直接读取 `mfeat.tar` |
| `animal`、`caltech101`、`cub`、`pie`、`scene15` | 对应的 MATLAB 特征文件，例如 `datasets/Animal.mat`。特征可放在 `X` 等 cell 字段或 `X1`、`X2` 等编号字段中，标签可用 `Y`、`gt` 等字段 |
| `mosi` | `datasets/mosi/aligned_50_pooled.pkl`，默认使用 `text`、`vision` |
| `mosei` | `datasets/mosei/mosei.pkl`，默认使用 `text`、`vision`、`audio` |

HAR 根据特征名划分加速度计和陀螺仪视图，并保留官方测试集。有 `subject_train.txt` 时，验证集按参与者留出。缺少该文件时按类别从官方训练集划分。mfeat 按原始文件的行顺序匹配六组特征，第 1 到 200 行对应数字 0，依此类推。

MOSI 和 MOSEI 使用 pickle 中的 `train`、`valid`（或 `val`）及 `test` 划分。输入应包含数值特征 `[N,D]` 或 `[N,T,D]`，以及 `regression_labels`、`labels` 等情感分数字段。`--task 2`（默认）按正负分类并过滤零分，`--task 7` 将分数取整为七类。时序特征按有效帧分批做均值聚合，但 pickle 反序列化仍需足够的内存。仅对来源可信的文件使用 `--trust-pickle`。

```bash
python data.py --dataset har
python data.py --dataset mfeat
python data.py --dataset animal
python data.py --dataset cub --data datasets/CUB-bak.mat
python data.py --dataset mosei --trust-pickle
python train_staged.py --dataset har
python train.py --dataset mfeat --modalities fac mor
```

若 MAT 标签字段名不在默认列表中，可用 `--label-key`。如果样本轴无法根据标签数量判断，可用 `--mat-sample-axis rows` 或 `cols`。读取 MATLAB v7.3 文件需要安装 `h5py`。
