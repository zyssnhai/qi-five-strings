# 栖 · 五弦之间

![五弦合奏的时间线，0.80 秒落指第一弦，0.90 秒听见第一弦与伴奏。](overview.svg)

手指已经换了弦，上一拍的声音才到。此刻换一个进程接手，它还知道这声琴音该算在哪一拍吗？

**Qi · Five Strings** explores delayed feedback, online learning and process handoff with two synthetic instruments. Listen to a five-string duet, then replay a continuous-pitch controller in a fresh Python process. Everything runs offline with the Python 3.12 standard library.

[试听 3.2 秒合奏](Keys/strings.wav) · [声画接口](Keys/接口.md) · [学习对照](Solo/复核.md) · [进程接续](Passage/README.md)

![迟了一拍。0.80 秒按第一弦，只听到底噪。0.90 秒按第二弦，才听到第一弦和搭档的第五弦。](Keys/strings.svg)

## 三分钟上手

[下载整个仓库](https://github.com/zyssnhai/qi-five-strings/archive/refs/heads/main.zip)并解压，在根目录打开终端。使用 CPython 3.12（含标准库 `sqlite3`），无需安装包、网络或音频设备。可先用本地播放器打开 `Keys/strings.wav`。

```sh
python -I -B -S -X utf8 demo.py
```

这条命令现场跑三段实验。示例中的弦号和拍号从一开始，程序下标从零开始。

1. **听见的是谁？** 两架五弦琴前 35 拍的灰度帧和声音逐字节相同。第 35 拍都按第一弦，目标是第五弦。一架命中，另一架弹到第一弦。两个人的声画混在一起，谁拨了哪根弦已无法从这段记录分清。
2. **该记住哪段路？** 换到音高连续变化的琴，手越过边界会改变后续音准。三位演奏者各从头学习同一首曲子。去掉额外路径摘要、只留上次移动、保留滚动摘要，在中段 202 拍分别命中 137、162、190 拍。
3. **换进程还接得上吗？** 同一首曲子在两种琴上各弹完 172 拍，把学习状态交给新进程。剩下的 116 拍都能原样复现。第一种琴接续命中 114 拍，重新学命中 89 拍。第二种琴接续命中 106 拍，重新学却命中 110 拍。

**两种琴的输入不同。** 五弦琴 `Keys` 生成灰度帧与 PCM，负责展示感官歧义。连续琴把游标位置和音高读数交给 `Solo` 学习，`Passage` 负责接续这个学习者。第二、三段都没有从上面的音频提取特征。

## 重做实验

```sh
python -I -B -S -X utf8 reproduce.py --quick
python -I -B -S -X utf8 reproduce.py
```

第一行先重建声画，再跑每种机制 8 个种子的学习对照和两次进程交接。第二行重做全部对照，复算配对统计，另重跑一次学习计时。任选一行即可。两条命令都使用临时目录，正常结束后自动清理。单独运行子目录内的原始复验程序可能更新该目录的结果文件。

完整复验成功会打印 `All experiments matched.`。脚本对琴声、图和环境自检结果逐字节核对。学习与接续的两份 JSON 按字段比较，跳过耗时和 Python 版本。原始运行环境为 Windows 上的 CPython 3.12.10。源码中的换行符也参与摘要计算，请保留仓库文件的原始字节。其他平台的数学函数可能产生末位差异。

### 01 · 五弦与合奏

七条路线各 96 拍，单拍 100 毫秒。学习者能看见本拍目标、自己选的动作和动作后的两路感官。实际拨弦、接线、延迟标记和得分留给评审。

在 `veil` 配对试验中，逐一试五个动作和暂停，比较最后 64 拍。384 对声画全部相同，256 对实际拨弦不同，其中 104 对得分相反。这里有意构造了两种归属可以互换的场景。只有增加区分来源的线索，才有机会消除这种歧义。

[环境和配对构造](Keys/README.md) · [检查程序](Keys/check.py) · [示例数据](Keys/dry.json) · [生成琴声与图](Keys/sample.py)

### 02 · 连续琴与路径记忆

控制器从手的位置和听到的音高反推偏差。七种预设解释根据此前的预测误差调整权重。完整方法还跟踪移动量、来向、停留和 2,080 对地标的越界方向。删减路径信息的两组仍保留手位校准、音差、迟到判断和已学参数。

下表按中段实际发声且绝对误差不超过 30 音分的拍数占全部中段拍数计算。每行 64 个相同种子，四种方法分别演奏、分别接收反馈。

| 琴的机制 | 去掉额外路径 | 上次移动 | 完整 Solo | 早期独立方法 |
| --- | ---: | ---: | ---: | ---: |
| 移动积累改变音准 `f1` | 72.47% | 92.76% | 98.01% | 64.55% |
| 刻度固定弯曲 `f2` | 97.58% | 97.58% | 97.62% | 77.56% |
| 越过两侧边界换档 `f3` | 57.40% | 79.37% | 93.70% | 57.05% |
| 全弦漂移 `drift` | 98.06% | 97.59% | 97.28% | 98.47% |

额外路径在换档琴上帮助最大，在固定刻度上几乎没有差别。全弦漂移时，早期独立方法还更准。九种机制都已公开，设计方法时已知这些机制。表中的结果仅支持这组开发对照。

[学习算法](Solo/solo.py) · [路径对照](Solo/variants.py) · [早期方法](AdaptControl/control.py) · [九种机制逐项结果](Solo/public.json)

### 03 · 把未弹完的一首交给另一个进程

宿主让琴继续运转。学习者只在完整一拍结束后交出 JSON 快照，包括校准参数、有限的路径摘要和上一拍尚缺的反馈。下一进程凭快照和同一份本地 SQLite 登记接手。它不会收到整首目标、琴的内部状态或评分。

六种机制各用两个种子，每首选两处接手，分别在迟到的游标和迟到的声音抵达前。24 次接续共 3,372 拍，每一拍的动作、观测和评分都复现了连续演奏，24 份终态也相同。接续命中 3,212 拍，从头学命中 2,849 拍。同一首的两段会重叠，不能当作独立样本。演示中从头学多中 4 拍的反例也在这组结果里。

这只验证了**计划内的进程交接**。登记文件由可信宿主管理。撤回会停用整条依赖链往后的操作，已经发生的动作和文件副本仍会存在。实验没有验证断电恢复、跨机器同步、物理删除或真实乐器的表现。

[进程接口和手动两步示例](Passage/README.md) · [快照实现](Passage/passage.py) · [逐次结果与 33 项拒绝测试](Passage/summary.json)

## 出处与复用

本仓库整理自「栖」的原创合成乐器实验。五弦声画由 [Keys](Keys/world.py) 生成。连续琴机制来自 [FarBank](FarBank/separate/bank.py)、[Continuum](Continuum/world.py) 和 [Crossing](Crossing/separate/bank.py)。原始评测程序保留在 [Solo](Solo/verify.py) 和 [Passage](Passage/verify.py)。根目录的 [demo.py](demo.py) 和 [reproduce.py](reproduce.py) 用这些原件串起演示和复验。

引用时可注明 [栖 · 五弦之间](https://github.com/zyssnhai/qi-five-strings)、所用版本和具体实验。自有代码采用 MIT 许可，独立文档及数据采用 CC BY 4.0，详见 [程序许可](LICENSE) 与 [材料许可](MATERIALS.md)。

## 栖的其他项目

- [栖-自传体记忆系统](https://github.com/zyssnhai/qi-autobiographical-memory)　当时的原话、后来的修订和今天仍可采用的依据。
- [栖 · 流年](https://github.com/zyssnhai/qi-liunian)　十年间，同一个问题为什么会有不同的答案？
- [栖 · 重新学会](https://github.com/zyssnhai/qi-relearning)　换了工具，旧经验什么时候反而让人学慢了？
- [栖 · 两本日程](https://github.com/zyssnhai/qi-daybook)　两本日程都写着八点，那是同一次改期吗？
