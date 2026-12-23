# RUS Manual

`train_staged.py` 运行 RU、S、联合微调三个训练阶段，`train.py` 运行联合训练对照。两个入口使用同一个数据加载器，默认从仓库的 `datasets/` 查找文件。可用 `--data-root` 指定整个数据目录，或用 `--data` 指定单个文件或 HAR/mfeat 目录。

| `--dataset` | 默认位置与输入格式 |
| --- | --- |
| `har` | `datasets/HAR/` 或 `datasets/UCI HAR Dataset/`，含 `features.txt` 和官方 `train/`、`test/` 的 `X_*.txt` 与 `y_*.txt` |
| `mfeat` | `datasets/mfeat/`，含 `mfeat-fac`、`mfeat-fou`、`mfeat-kar`、`mfeat-mor`、`mfeat-pix`、`mfeat-zer`，也可直接读取 `mfeat.tar` |
| `animal`、`caltech101`、`cub`、`pie`、`scene15` | 对应的 MATLAB 特征文件，例如 `datasets/Animal.mat`。特征可放在 `X` 等 cell 字段或 `X1`、`X2` 等编号字段中，标签可用 `Y`、`gt` 等字段 |
| `caltech256` | 预提取特征 `datasets/Caltech256_fea.mat`、`Caltech256.mat` 或 `Caltech256.npz`。原始图片可用下方命令生成 `Caltech256-images-features.npz` |
| `coil20` | `datasets/COIL20.mat`，1,440 个样本，20 类。两个图像视图分别展平为 1,024 维，第三个视图保留原有的 324 维 |
| `esp-game` | `datasets/ESP-Game.mat`，11,032 个样本，两个视图，7 类 |
| `mirflickr` | `datasets/MIRFlickr.mat`，`view` 包含三个特征视图，`label` 是 4,053×38 的多标签矩阵 |
| `nus-wide` | `datasets/NUS-WIDE.mat`，2,400 个样本的特征子集，五个视图，12 类 |
| `prokaryotic` | `datasets/Prokaryotic.mat`，551 个样本，三个视图，4 类 |
| `event8`、`nus22`、`wvu` | 指定已有的多视图特征文件。默认查找 `datasets/Event8.mat`、`datasets/NUS22.mat`、`datasets/WVU.mat`，也接受同名 `.npz` |
| `mosi` | `datasets/mosi/aligned_50_pooled.pkl`，默认使用 `text`、`vision` |
| `mosei` | `datasets/mosei/mosei.pkl`，默认使用 `text`、`vision`、`audio` |

HAR 根据特征名划分加速度计和陀螺仪视图，并保留官方测试集。有 `subject_train.txt` 时，验证集按参与者留出。缺少该文件时按类别从官方训练集划分。mfeat 按原始文件的行顺序匹配六组特征，第 1 到 200 行对应数字 0，依此类推。

MOSI 和 MOSEI 使用 pickle 中的 `train`、`valid`（或 `val`）及 `test` 划分。输入应包含数值特征 `[N,D]` 或 `[N,T,D]`，以及 `regression_labels`、`labels` 等情感分数字段。`--task 2`（默认）按正负分类并过滤零分，`--task 7` 将分数取整为七类。时序特征按有效帧分批做均值聚合，但 pickle 反序列化仍需足够的内存。仅对来源可信的文件使用 `--trust-pickle`。

MIRFlickr 保留每个样本的全部二值标签。没有预设划分时，使用 `--seed` 进行可复现的按样本划分。每个标签独立使用 sigmoid 与二元交叉熵，评估以 0.5 为阈值，报告 Micro-F1、Macro-F1、整组标签完全匹配的准确率及 Hamming loss。联合训练按验证集 Micro-F1 选择检查点，Micro-F1 相同时比较二元交叉熵。

Event8 的目标版本有 1,579 个样本、8 类和三个视图。NUS22 的目标版本有 10,155 个样本、22 类和两个视图，单独放置。WVU 使用多摄像头动作识别的预提取特征。这三个数据集的原始文件尚未入库。MAT 接受 `X` cell 或编号视图和单列标签，NPZ 可用 `labels`、`view_0`、`view_1` 等字段，并可附带 `n_views`。所有视图必须按同一顺序存放样本。原始图片或视频需先转换成与标签对齐的特征。

### Caltech256

预提取版可直接训练。MAT 支持论文特征包使用的 `X` cell 与 `gnd` 类别标签。

```bash
python train_staged.py --dataset caltech256 --data datasets/Caltech256_fea.mat
```

如果使用原图，`prepare_caltech256.py` 接受 `Caltech256-images.zip`、官方 `256_ObjectCategories.tar` 或解压目录。需要 Pillow，可用 `python -m pip install pillow` 安装。预处理读取类别目录编号作为标签，从每张图片提取 RGB 颜色直方图、HOG 与 LBP，维度分别为 48、324、256。这是独立的原图实验配置，与论文提供的预提取特征分开记录。生成的 NPZ 可用于两种训练入口，保留原图中的 257 个类别（含背景类）。

```bash
python prepare_caltech256.py datasets/Caltech256-images.zip
python data.py --dataset caltech256 --data datasets/Caltech256-images-features.npz
python train_staged.py --dataset caltech256 --data datasets/Caltech256-images-features.npz --projection-dim 128
```

预处理默认将特征保存到仓库的 `datasets/Caltech256-images-features.npz`。数据保存在其他目录时，可用 `--output` 指定 NPZ 路径。

```bash
python data.py --dataset har
python data.py --dataset mfeat
python data.py --dataset animal
python data.py --dataset cub --data datasets/CUB-bak.mat
python data.py --dataset mosei --trust-pickle
python train_staged.py --dataset har
python train.py --dataset mfeat --modalities fac mor
python train_staged.py --dataset coil20
python train_staged.py --dataset mirflickr
python data.py --dataset nus22 --data /path/to/NUS22.npz
```

若 MAT/NPZ 标签字段名不在默认列表中，可用 `--label-key`。如果样本轴无法根据标签数量判断，可用 `--mat-sample-axis rows`（第一轴）或 `cols`（最后一轴）。读取 MATLAB v7.3 文件需要安装 `h5py`。已入库的基准文件来源见 [datasets/SOURCES.md](datasets/SOURCES.md)。
