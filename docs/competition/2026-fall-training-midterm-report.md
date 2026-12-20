# 2026 秋季训练系统赛道中期报告（环境与基线阶段）

> 更新日期：2026-12-04  
> 参赛者：于鸿伟（GitHub: `hongwei-2026`）  
> 赛题编号：待以赛事网站“我的赛题”页面为准

## 1. 阶段目标

本阶段完成 InfiniTrain 源码准备、RTX 5090 环境核验、CUDA/NCCL 构建、单机双卡通信验证和全量基线测试，为后续赛题实现、正确性对齐及性能优化建立可复现基线。

代码仓库：<https://github.com/hongwei-2026/InfiniTrain>

## 2. 硬件与软件环境

| 项目 | 配置 |
| --- | --- |
| GPU | 2 × NVIDIA GeForce RTX 5090 |
| 单卡显存 | 32 GB（`nvidia-smi` 显示 32607 MiB） |
| GPU 架构 | Blackwell，CUDA Architecture 120 |
| GPU 驱动 | 610.43.02 |
| CUDA Toolkit | 12.8.61 |
| PyTorch | 2.6.0a0+nv25.01（CUDA 12.8） |
| cuDNN | 9.7.0 |
| NCCL | 镜像自带 2.25.1；验证使用 2.27.3 运行时库 |
| CPU 内存 | 96 GiB |
| 数据盘 | 98 GB，基线阶段约 93 GB 可用 |
| 构建工具 | GCC/G++ 13.3、CMake 3.31.4、Ninja |

### 2.1 双卡拓扑限制

两张 RTX 5090 通过跨 NUMA 的 `SYS` 路径互联，无 NVLink，CUDA peer access 为 `False`。这不影响功能验证和 NCCL 双卡训练，但可能限制 DDP 扩展效率。后续性能报告必须同时给出单卡吞吐、双卡吞吐和实测加速比，不以理论峰值代替测试结果。

## 3. 基线构建

使用以下关键配置完成 Release 构建：

```bash
cmake -S . -B build/baseline -G Ninja \
  -DUSE_CUDA=ON \
  -DUSE_NCCL=ON \
  -DUSE_OMP=ON \
  -DBUILD_TEST=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/baseline -j16
```

结果：配置成功，341/341 个构建步骤完成，InfiniTrain 示例程序及测试程序均成功生成。

## 4. NCCL 双卡验证

### 4.1 发现的问题

镜像自带 NCCL 2.25.1 在 RTX 5090 上执行双进程 AllReduce 时失败，日志包含：

```text
NCCL WARN Cuda failure 1 'invalid argument'
ncclMaxSharedMem 82240 > device maxSharedMem 79856
```

该问题属于预装通信库与 Blackwell GPU 的兼容性问题，不是 InfiniTrain 算法错误。

### 4.2 处理与结果

在数据盘隔离安装 NCCL 2.27.3，通过运行时预加载使用新版本，未覆盖系统 Python 或 CUDA 环境。双进程 AllReduce 验证结果：

```text
rank 0: sum=3.0
rank 1: sum=3.0
NCCL runtime: 2.27.3+cuda12.9
```

结论：单机双卡 NCCL 通信可用。由于两卡无 P2P，通信实际走共享内存/系统总线，后续需重点观察 DDP 加速比。

## 5. 全量基线测试

测试命令：

```bash
LD_PRELOAD=/data/nccl-2.27.3/nvidia/nccl/lib/libnccl.so.2 \
  ctest --test-dir build/baseline --output-on-failure -j1
```

测试结果：

```text
100% tests passed, 0 tests failed out of 335
317 passed, 18 skipped, 0 failed
Total Test time (real) = 74.19 sec
```

18 个跳过项由测试自身的设备/数据类型条件决定，未出现失败项。CUDA stream、checkpoint、optimizer、autograd、data loader 及 context parallel 等测试均已通过。

## 6. 机器适用性判断

这台双 RTX 5090 机器可以用于训练系统赛道：

- 对视觉训练赛题，可覆盖单卡训练、双卡 DDP、正确性和吞吐测试；双卡数量满足 DDP 加分项的硬件要求。
- 对 View/Stride/Transpose 优化赛题，可覆盖 CUDA 正确性和性能测试；双卡不是核心要求，但可用于回归并行训练。
- 主要风险是两卡无 NVLink/P2P，双卡加速比可能低于有高速互联的服务器；需要以实测结果决定是否继续冲击 DDP 性能加分。
- 约 93 GB 的可用数据盘足够 CIFAR-10、构建产物和常规 profiling；若选用大模型并保留多份 checkpoint，需要及时清理或扩容。

## 7. 下一阶段计划

1. 以赛事网站显示的准确赛题编号创建正式提交分支：`2026-fall-hongwei-2026-<赛题号>`。
2. 按赛题实现功能并补充最小单元测试，先完成正确性闭环，再进行性能优化。
3. 固定随机种子、数据划分、batch size、精度和 warm-up 规则，建立 InfiniTrain 与 PyTorch 的可比基线。
4. 记录单卡/双卡吞吐、显存、精度或 loss 误差，以及 profiler 证据。
5. 整理各平台结果截图、最终赛题报告、签署的 `HONOR_CODE.md` 和 `REFERENCE.md`，再按官方命名规范发起 PR。

## 8. 当前进度

- [x] 创建个人 GitHub Fork
- [x] 部署 InfiniTrain 及第三方依赖
- [x] 完成 RTX 5090 / CUDA 12.8 Release 构建
- [x] 定位并处理 NCCL 双卡兼容问题
- [x] 完成 335 项基线测试，0 失败
- [ ] 确认赛事网站中的准确赛题编号
- [ ] 创建正式提交分支并开始赛题实现
- [ ] 完成正确性、精度和性能验收
- [ ] 补齐截图、荣誉承诺与引用清单

## 9. 中期结论

当前硬件、编译链、CUDA 执行和单机双卡通信均已打通，InfiniTrain 主干在该环境的全量基线测试无失败。下一阶段的唯一前置输入是准确赛题编号；确认后即可切入对应实现与验收指标。
