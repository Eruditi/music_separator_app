# 贡献指南

欢迎参与 music_separator_app！修 bug、补文档、改进分离质量，都欢迎。错字和文档修正直接提 PR，不用先开 issue。

## 本地跑起来

- Python 3.10+，先 `pip install -r requirements.txt`（目前只依赖 Demucs，无 Spleeter）
- 界面起来后先试一首歌的分离，确认模型下载和推理链路通

## 改代码的规矩

- 模型与推理逻辑放根目录模块（main.py、models.py 等），路径、端口、模型缓存位置都从配置读，不要写死在代码里
- 依赖只加必要的：加依赖前先确认 Demucs 生态里没有现成的
- 改到用法的，README 同步更新

## 提 PR 前自检

- PR 描述说清楚改了什么、为什么改
- 跑一遍测试：`python -m pytest tests -q`
- 顺手确认 `python -m compileall -q .` 没有语法错
- 中文或英文均可

## PR 上的自动评审

PR 打开或更新后会自动跑一次评审，给出改动摘要和可能的 bug 提示。评审意见只作参考，不阻塞合并；不同意的直接回帖说明原因即可，不用为了让提示消失去改代码。

## 报 bug

开 issue 写清楚：歌曲样本（可脱敏）、Demucs 版本、期望输出 vs 实际输出。
