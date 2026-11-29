# LingBot-VLA 2.0 · SO101 腕带操作

用 SO101 采集的双相机示范微调 LingBot-VLA 2.0，让同一个策略按英文指令预测两种动作：将腕带放进碟子，或将腕带放到张开的手掌上。训练使用两张 RTX 3090，离线推理使用其中一张。模型实现、分布式训练和动作生成均来自 [Robbyant 官方代码](https://github.com/Robbyant/lingbot-vla-v2/tree/be969b8fd117fb70550c5d4bf4bc328211b5b1b6)。本仓库提供 SO101 的数据映射、训练配置、权重校验和回放评估。

## 本机实测

双卡先完成 2 步参数更新，再从包含优化器状态的分布式检查点恢复至 100 步。训练日志覆盖全部 100 步，跳过批次数为 0。动作输出层共有 42,240 个权重元素，同精度比较时，官方基座到第 2 步有 1,422 个元素发生变化，第 2 到第 100 步有 2,662 个元素发生变化。三个导出分片的 SHA256 与回放加载的权重逐一吻合。

单张 RTX 3090 在 20 个完整留出集上执行了 121 次推理，覆盖 5,581 帧。全部输出均为有限数值，动作块形状为 `[50, 6]`。每块推理中位耗时 0.818 秒，P95 为 0.847 秒，统计包括模型输入处理和动作还原，视频解码在计时前完成。PyTorch 峰值分配显存为 12.14 GiB。

| 留出场景 | 模型关节误差（°） | 保持当前关节位置（°） | 模型夹爪误差（点） | 保持当前夹爪开度（点） |
|---|---:|---:|---:|---:|
| 放入碟子 | 22.69 | 13.89 | 6.21 | 8.65 |
| 静止手掌 | 20.64 | 14.35 | 6.30 | 6.66 |
| 移动手掌 | 23.44 | 13.03 | 5.20 | 6.91 |

表中为逐帧平均绝对误差，每个动作块的对照值将观测时的关节位置和夹爪开度重复 50 帧。三个场景中，模型的夹爪误差均低于这个对照，关节角误差均高于对照。本轮验证了本机训练、导出和离线推理的可复现性。真机抓取与递送成功率留待实机测试。

![训练损失、留出示范的关节角误差和权重身份](results/verification.png)

[完整运行记录与分片校验值](results/local-run.json) · [100 步训练日志摘录](results/training.csv)

## 数据和机器人接口

| 示范 | 训练集数 | 留出集数 | 训练帧数 | 留出帧数 |
|---|---:|---:|---:|---:|
| 放入碟子 | 40 | 10 | 10,045 | 2,714 |
| 放到静止的手掌 | 20 | 5 | 5,624 | 1,245 |
| 放到移动的手掌 | 20 | 5 | 5,990 | 1,622 |

原始记录为 30 FPS 的 LeRobot v3.0 数据。两个手掌场景共用指令 `Pick up the wristband and place it on the person's open palm.`。放碟指令为 `Pick up the wristband from the table and place it in the dish.`。

`top` 视角为 640 × 480，`wrist` 为 480 × 640（均按宽 × 高）。原视频已经包含采集时的旋转。模型使用顶视和左腕视角槽，第三路视角由掩码屏蔽。前五维按 shoulder pan、shoulder lift、elbow flex、wrist flex、wrist roll 顺序传入，单位为度。第六维为标定后的夹爪开度，范围为 0–100。动作使用绝对位置，在模型 55 维布局中占用索引 0–4 和 28。[SO101 映射](configs/robot_configs/so101.yaml) · [整集划分](configs/episodes.json)

## 环境和权重

工作环境为 Linux、Python 3.12、PyTorch 2.8.0、TorchCodec 0.6.0、Transformers 4.57.3 和 LeRobot 0.4.2。已有官方训练环境时可直接激活。首次安装可使用固定提交中的环境脚本，并准备可解码 AV1 的 FFmpeg 及可用的 CUDA 工具链。

```bash
export LINGBOT_ROOT=/path/to/lingbot-vla-v2
git clone https://github.com/Robbyant/lingbot-vla-v2.git "$LINGBOT_ROOT"
git -C "$LINGBOT_ROOT" checkout be969b8fd117fb70550c5d4bf4bc328211b5b1b6
bash "$LINGBOT_ROOT/tools/create_train_env.sh"
conda activate lingbotvla
export PYTHONPATH="$LINGBOT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
```

在本仓库根目录执行后续命令。首次安装可用 `python -m pip install -r requirements-so101.txt` 补齐 LeRobot 数据工具依赖。上游的多数据集清单按空格分列，请使用路径中没有空格的项目目录。将 `CHECKPOINT_ROOT` 指向含有下列三个子目录的目录。

| 子目录 | 来源与内容 |
|---|---|
| `lingbot-vla-v2-6b` | [LingBot 官方基座](https://huggingface.co/robbyant/lingbot-vla-v2-6b/tree/11c703bf6a5c1f45b3b69168482da11fdbba53d7)。保留模型分片、`depth/` 及 `dino_video/`。 |
| `Qwen3-VL-4B-Instruct` | [Qwen 视觉语言配置、分词器和图像处理文件](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)。 |
| `moge-2-vitb-normal` | [MoGe-2 深度教师](https://huggingface.co/Ruicheng/moge-2-vitb-normal/tree/ca5f0e07ff01d3e5a364c1d954ed12ee1814b368) 的 `model.pt`。 |

```bash
export CHECKPOINT_ROOT=/path/to/checkpoints
export DATA_ROOT=/path/to/local-datasets
repo_root="$PWD"
(cd "$CHECKPOINT_ROOT/lingbot-vla-v2-6b" && sha256sum -c "$repo_root/configs/base.sha256")
```

## 训练

原始示范保存在本地。`DATA_ROOT` 下三个数据集目录应与 [划分文件](configs/episodes.json) 的 `source` 一致。准备脚本通过 LeRobot 重排分集索引，直接引用原视频及时间戳。归一化统计从 80 集训练数据的原始帧逐帧计算，使用 1% 和 99% 分位数。请保留原视频目录以便训练与回放读取。

```bash
python scripts/prepare_data.py "$DATA_ROOT"
python scripts/check_mapping.py "$DATA_ROOT"
mkdir -p runs/logs
set -o pipefail
python scripts/train.py --steps 2 2>&1 | tee runs/logs/train2.log
ckpt2=runs/train/checkpoints/global_step_2/hf_ckpt
python scripts/checkpoint.py "$CHECKPOINT_ROOT/lingbot-vla-v2-6b" "$ckpt2" --output runs/checkpoint2.json
python scripts/train.py --steps 100 --resume 2>&1 | tee runs/logs/train100.log
```

双卡使用 FSDP2 参数分片，每卡每步 1 个样本，全局批量为 2。冻结 Qwen3-VL 主干，更新动作专家等可训练参数，使用梯度检查点及官方深度、视频辅助损失。学习率为 5 × 10⁻⁵，启用官方 MoE 专家学习率缩放。`--steps` 指累计优化步数。首次准备完成后可复用 `runs/data`。

## 单卡离线推理

```bash
ckpt100=runs/train/checkpoints/global_step_100/hf_ckpt
python scripts/checkpoint.py "$ckpt2" "$ckpt100" --output runs/checkpoint100.json
CUDA_VISIBLE_DEVICES=0 python scripts/replay.py --checkpoint "$ckpt100"
```

回放使用官方推理类严格加载导出分片。每次向模型提供当前双相机画面、六维关节状态和任务文字，预测未来 50 帧的六维绝对动作，再与同一时间段的示范比较。最后一个动作块只统计本集剩余帧。`--task dish` 选择放碟，`--task palm` 包含两类手掌示范。完整回放结果保存在 `runs/replay.json`。关节误差使用度，夹爪误差按 0–100 的开度点数报告。

按上面的两阶段训练和完整回放命令运行后，执行 `python scripts/report.py` 可根据本地日志与实际权重校验值重新生成 `results/` 中的报告、训练曲线和验证图。
