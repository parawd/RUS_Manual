# RUS 多视图数据下载记录

本包保留各来源的原始 MAT 文件。

## COIL20.mat

1440 个样本，3 个视图，20 类。
视图矩阵形状为 `[(1440, 32, 32), (1440, 32, 32), (1440, 324)]`。

SHA-256 `2511f221bbde2ccd7277cc969f9adab194c57f04114f14dc75833313db39bcf3`

[源文件](https://raw.githubusercontent.com/wangemm/AGCL-TMM-2022/c141ff4ea2a7067d3aa2212d488a8b350abc81e8/data/COIL20/COIL20.mat)

## ESP-Game.mat

11032 个样本，2 个视图，7 类。
视图矩阵形状为 `[(11032, 100), (11032, 100)]`。

SHA-256 `6d207c8b5764fa469f38f24b5f41e309d4dd160e8131f18cad364d856f70e9fe`

[源文件](https://raw.githubusercontent.com/ZihanFang11/2024_AAML_ACMMM/8083f45b723290cdca4d2deca156ad7d77cf69cb/data/esp_game.mat)

## MIRFlickr.mat

4053 个样本，3 个视图，38 个标签列。
视图矩阵形状为 `[(4053, 100), (4053, 512), (4053, 100)]`。

SHA-256 `a1fa5aea65009a06590360fea968fe4761b8da87c0820998793be86c06059c31`

[源文件](https://raw.githubusercontent.com/hpinty/Multi-view-Multi-label-learning/a12aeb849c9a27efc7c9987168d3ba2e90f42136/data/MIRFlickr.mat)

## NUS-WIDE.mat

2400 个样本，5 个视图，12 类。
视图矩阵形状为 `[(2400, 64), (2400, 144), (2400, 73), (2400, 128), (2400, 225)]`。

SHA-256 `f1171f38374ea3645975de25ebc4b71f077a4365270906d6aadfc76118b7cf84`

[源文件](https://raw.githubusercontent.com/ChuanbinZhang/Multi-view-datasets/03ead31e6538322e4e0701c3c28a01595c1a015d/NUS-WIDE.mat)

## Prokaryotic.mat

551 个样本，3 个视图，4 类。
视图矩阵形状为 `[(551, 393), (551, 3), (551, 438)]`。

SHA-256 `20471598a8c819fb35e94f102cda4300a3b4f2cd185d3cbe0ea06e0349a7ed7c`

[源文件](https://raw.githubusercontent.com/ChuanbinZhang/Multi-view-datasets/03ead31e6538322e4e0701c3c28a01595c1a015d/Prokaryotic.mat)

COIL20 含一个图像张量视图，接入二维特征模型时需要展平。
NUS-WIDE 是 2,400 个样本的单标签特征子集。
MIRFlickr 使用多标签矩阵。
