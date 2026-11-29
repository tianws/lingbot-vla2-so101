# LingBot-VLA 2.0 在 SO101 上的训练与推理

这个项目把 LingBot-VLA 2.0 接到 SO101 单臂的双相机示范数据上。策略接收顶视图、腕部图像、当前关节状态和英文指令，输出五个关节和夹爪的绝对位置序列。模型、动作专家和分布式训练器来自 [Robbyant 官方实现](https://github.com/Robbyant/lingbot-vla-v2/tree/be969b8fd117fb70550c5d4bf4bc328211b5b1b6)。

本机已完成双 RTX 3090 微调、权重导出和单卡离线推理。校验时直接比较官方基座与导出模型的动作输出层，并逐个核对导出文件与推理实际加载分片的 SHA256。[模型校验记录](docs/model-verification.json) · [验证图](docs/model-verification.png)

## SO101 数据接口

| 输入或输出 | 约定 |
|---|---|
| 顶视与腕部图像 | LeRobot v3.0 的 `observation.images.top` 和 `observation.images.wrist`。顶视为 640 × 480，腕部为 480 × 640（宽 × 高），使用录制时的朝向。分别映射到模型的顶视和左腕视角。 |
| 关节状态与动作 | 按 shoulder pan、shoulder lift、elbow flex、wrist flex、wrist roll、gripper 排列。前五维以度为单位，夹爪使用 0–100 的标定开度。 |
| 模型动作空间 | 关节占用 55 维布局的索引 0–4，夹爪占用索引 28。后处理将动作还原为 SO101 的六维控制量。 |
| 指令 | 放碟使用 `Pick up the wristband from the table and place it in the dish.`。静止手掌和移动手掌共用 `Pick up the wristband and place it on the person's open palm.`。 |

相机名称、关节顺序和动作槽由同一份配置定义。训练期间保存该配置、归一化统计和数据划分的指纹，回放时据此核对输入。[SO101 映射配置](configs/robot_configs/so101.yaml)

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
repo_root="$PWD"
(cd "$CHECKPOINT_ROOT/lingbot-vla-v2-6b" && sha256sum -c "$repo_root/configs/base.sha256")
```

## 准备数据

将三组 30 FPS 的 LeRobot 数据以目录或符号链接放在 `DATA_ROOT` 下。目录名分别为 `dish`、`palm_static` 和 `palm_moving`。准备工具按完整 episode 划分训练与留出集，保留原始视频和时间戳，从训练集估计关节和夹爪的归一化统计。准备完成后，保留原视频目录供训练和推理读取。

```bash
export DATA_ROOT=/path/to/local-datasets
python scripts/prepare_data.py "$DATA_ROOT"
python scripts/check_mapping.py "$DATA_ROOT"
```

可使用 `--seed` 和 `--validation-fraction` 调整划分。已有自己的划分时，给准备命令传入 `--splits /path/to/episodes.json`。该文件以三组目录名作为键，每组包含源数据目录名 `source` 以及按原始 episode 编号指定的 `train`、`validation` 数组。实际划分和运行产物写入本机的 `runs/`。

## 双卡训练

在环境变量 `TRAIN_STEPS` 中指定本次训练的优化步数，再运行下面的命令。训练使用 FSDP2 分片和梯度检查点，冻结 Qwen3-VL 主干，微调动作专家，并使用官方深度与视频辅助损失。每个进程的批量为 1，全局批量为 2。训练结束时导出 Hugging Face 格式的权重分片。

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/train.py --steps "${TRAIN_STEPS:?请先设置本次训练的目标步数}"
```

继续已有训练时，使用 `--resume` 并把 `--steps` 设为新的累计目标。训练器使用 `runs/train/checkpoints/` 中保存的模型和优化器状态恢复。[训练入口](scripts/train.py)

## 单卡部署与离线推理

在同一台机器上，选择已导出的检查点，用 SO101 记录的相机图像和关节状态运行策略。回放调用官方 `LingBotVlaV2InferencePolicy`，按训练时的映射还原动作。默认覆盖两条指令，也可用 `--task dish` 或 `--task palm` 选择任务。

```bash
MODEL_DIR="$PWD/runs/train/checkpoints/global_step_${TRAIN_STEPS}/hf_ckpt"
CUDA_VISIBLE_DEVICES=0 python scripts/replay.py --checkpoint "$MODEL_DIR"
```

运行下列命令可生成该模型的校验记录。工具核对官方基座分片，在相同精度下检查动作输出层的权重更新，并比较导出分片与推理加载分片的校验值。[推理入口](scripts/replay.py) · [权重校验工具](scripts/checkpoint.py)

```bash
python scripts/checkpoint.py "$CHECKPOINT_ROOT/lingbot-vla-v2-6b" "$MODEL_DIR" \
  --replay runs/replay.json --output runs/model-verification.json
```
