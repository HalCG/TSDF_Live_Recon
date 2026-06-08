# 边扫性能优化报告：方案、开关与实测数据

**TSDF_Live_Recon** 手持结构光路径（帧间 ICP + TSDF + 预览）的**优化思路、配置开关、对照实测**集中在本文。  
场景尺度 / 体积盒 / 门控调参见 [tuning-scene-params.md](tuning-scene-params.md)。

**实测环境（下文表格统一）**：MinGW Release · SK3D `pink_guitar` 60 帧 · `playback_fps=0` · `TSDF_AUTO_EXIT=1`。

---

## 0. 一页结论

| 已做 | 效果（相对基线） | 产品建议 |
|------|------------------|----------|
| 抽稀（stride / max_pts / iters） | 把 ICP 从「秒级」压到可交互 | **主手段**；当前 live≈1800 点、stride=3、iters=6 |
| `nn_backend=voxel_hash` | ~1.8k 点几乎打平 brute；~12k 点约快 10% | `nn_point` 默认开；密点更值 |
| `icp_omp=true`（4 线程） | align 约 **2.4×**；墙钟约 **1.6×** | **默认开**；对照用 `false` |
| `icp_mode=projective_plane` | align 约 **7.6×**（30→3.9 ms）；墙钟约 **1.3×** | **live 默认**；对照见 §3.3 |
| 体积盒 / UI stride / 不写盘 / Integrate OpenMP | 减融合与 UI 成本 | 已用于 live |

**已立项、未做（下一档）**：金字塔 ICP → 稀疏 TSDF 体积 / GPU → 异步 I/O（见 §6）。

跑完看控制台 `[Perf]`，并写 `out/perf_<tag>.txt`（如 `proj_plane_omp1` / `voxel_hash_omp1`）。

---

## 1. 流水线热点

```
读帧 → 反投影 → 帧间 ICP → 门控 → TSDF Integrate →（可选）UI 提点
```

结束：`ExtractPointCloud` / Marching Cubes → 可选写盘。

| 阶段 | 复杂度 | 说明 |
|------|--------|------|
| **帧间 ICP** | 点数 × 迭代 × 近邻查询 | 曾是主热点；抽稀 + 哈希 + OMP 后可交互 |
| TSDF Integrate | 视锥体素数 × 帧数 | 盒大/体素细变慢；外层 z 已 OpenMP |
| UI 提点 | 与 preview stride 成反比 | 只影响流畅度 |
| 终稿 MC | 体积规模 | 只做一次；边扫勿每帧构网 |

---

## 2. 已实现方案（怎么做的）

实现：`src/slam_pose_provider.cpp`（`BackProject` / `AlignClouds` / 投影点到平面）、`include/tsdf_recon/voxel_hash_nn.hpp`。

### 2.1 减点数（产品主加速）

| 参数 | 作用 | live 当前 |
|------|------|-----------|
| `backproject_stride` | 深度每隔 stride 像素投一点 | **3** |
| `max_icp_points` | ICP 前均匀截到上限 | **1800**（代码默认 2000） |
| `icp_iterations` | ICP 轮数 | **6**（代码默认 8） |

量级直觉：

| 设定 | 约略工作量 |
|------|------------|
| 暴力 N≈M≈1e4，iters=10 | ~1e9 距离比较 |
| 抽稀 ~1800，iters=6 | ~2e7 |
| 同上 + 哈希邻域 | 再降（密点更明显） |

### 2.2 最近邻：`nn_backend`

| 值 | 含义 |
|----|------|
| `voxel_hash`（默认） | 目标云建哈希，`cell=max_corr`，查 3×3×3 邻桶 |
| `brute` | 每源点扫全部目标（对照） |

哈希只建一次；语义与「`max_corr` 内最近点」一致，门控不用改。

### 2.3 ICP 内层并行：`icp_omp`

| 值 | 含义 |
|----|------|
| `true`（默认） | OpenMP 并行找对应 → per-point 缓冲 → 串行归约；刚体求解串行 |
| `false` | 全程串行对照 |

与 `nn_backend` **正交**，可组合对比。

### 2.4 非 ICP 侧

| 手段 | 配置 |
|------|------|
| UI 青/橙抽稀 | `preview_depth_stride` / `preview_fused_stride` |
| 边扫不构网 | `preview_mesh_every_n=0` |
| 体积收紧 | `fusion.volume_*` |
| 体素略粗 | `voxel_length` / `sdf_trunc≈3～4×voxel` |
| Integrate 并行 | OpenMP（`tsdf_fusion.cpp`） |
| 终稿不写盘 | `export_mesh` / `export_preview` = false |

### 2.5 投影 ICP / 点到平面：`icp_mode`

| 值 | 含义 |
|----|------|
| `nn_point`（代码默认） | 源/目标点云 3D NN（`nn_backend`）+ 点到点 Kabsch；旧 bench 对照路径 |
| `projective_plane`（live） | 关键帧保存深度并建顶点/法向图；源点经 `T` 投到关键帧像素取对应；点到平面 6×6 增量；RMSE 为平面残差 |

投影路径不建 `VoxelHashNN`；`icp_omp` 仍并行扫源点。门控字段不变。

---

## 3. 实测数据

### 3.1 `brute` vs `voxel_hash`（钉死 `icp_omp=false`）

**默认档**（与旧 live 点数同：stride=3，max=1800，iters=6）

| 指标 | brute | voxel_hash |
|------|------:|-----------:|
| align 平均 ms | **75.6** | **76.6** |
| align 合计 ms | 4461 | 4517 |
| 墙钟 wall_ms | 6621 | 6704 |
| accepted / rejected | 60 / 0 | 60 / 0 |
| 网格 verts / tris | 5256 / 9950 | 同左 |

→ ~1.8k 点几乎打平；产品路径主要靠抽稀。

**密点档**（stride=1，max=12000；末帧约 12.6k/13.0k）

| 指标 | brute | voxel_hash |
|------|------:|-----------:|
| align 平均 ms | **2697** | **2427** |
| align 合计 ms | 159114 | 143195 |
| 墙钟 wall_ms | 161016 | 145019 |
| accepted / rejected | 60 / 0 | 60 / 0 |
| 网格 verts / tris | 4878 / 9197 | 同左 |

→ 哈希约 **快 10%**；质量一致。

配置：`bench_nn_brute.json` / `bench_nn_voxel_hash.json`（及 `*_dense`）。  
旧结果文件：`out/perf_nn_*_default.txt`、`out/perf_nn_*_dense.txt`。

### 3.2 `icp_omp=0` vs `1`（钉死 `nn_backend=voxel_hash`，默认点数档）

| 指标 | omp0 串行 | omp1（4 线程） |
|------|----------:|---------------:|
| align 平均 ms | **77.0** | **31.7** |
| align 合计 ms | 4541 | 1871 |
| 墙钟 wall_ms | 6865 | 4206 |
| accepted / rejected | 60 / 0 | 60 / 0 |
| 网格 verts / tris | 5256 / 9950 | 同左 |

→ align 约 **2.4×**；墙钟约 **1.6×**（还含 Integrate/UI/构网）。

配置：`bench_icp_omp0.json` / `bench_icp_omp1.json`。  
结果：`out/perf_voxel_hash_omp0.txt` / `out/perf_voxel_hash_omp1.txt`。

### 3.3 `nn_point` vs `projective_plane`（钉死 omp=1、同点数档）

**前后对照**：前 = `icp_mode=nn_point`（`bench_icp_omp1.json`）；后 = `projective_plane`（`bench_icp_proj_plane.json`）。  
同机 MinGW Release · `pink_guitar` 60 帧 · `playback_fps=0` · `TSDF_AUTO_EXIT=1` · `icp_omp=true`。  
原始结果：`out/perf_voxel_hash_omp1.txt` / `out/perf_proj_plane_omp1.txt`。

| 指标 | 前 nn_point | 后 projective_plane | 相对前 |
|------|------------:|--------------------:|--------|
| align 平均 ms | **30.1** | **3.93** | **快 7.6×** |
| align 合计 ms | 1774 | 232 | 快 7.6× |
| align min / max ms | 22.9 / 41.1 | 2.28 / 7.15 | — |
| 墙钟 wall_ms | 4306 | 3369 | **快 1.28×** |
| accepted / rejected | 60 / 0 | 60 / 0 | 持平 |
| 网格 verts / tris | 5256 / 9950 | 4681 / 8808 | 轨迹略异 |

结论：ICP 本身从约 30 ms/帧降到约 4 ms/帧；墙钟仍含 Integrate/UI/终稿构网，故整体约 1.3×。两边全帧接受；投影路径位姿与 NN 不完全相同，网格规模有差异属预期。

### 3.4 怎么读

1. **质量**：同参下 accept/reject、网格规模接近 → 模式切换未明显伤融合。  
2. **NN**：1.8k 点哈希收益小；点数上去才拉开。  
3. **OMP**：同点数档收益明显，是当前默认该开的原因。  
4. **投影**：相对 `nn_point` 比的是关联+残差语义，不只是毫秒；RMSE 量纲仍是米但含义不同。  
5. 对比时一次只动一个开关（NN 对照钉 `icp_omp=false`；OMP 对照钉 `voxel_hash`；投影对照钉 omp1）。

---

## 4. 当前 live 配置速查

`configs/live_scan.json`（性能相关）：

```json
"slam": {
  "backproject_stride": 3,
  "icp_iterations": 6,
  "max_icp_points": 1800,
  "icp_mode": "projective_plane",
  "nn_backend": "voxel_hash",
  "icp_omp": true
},
"fusion": {
  "preview_depth_stride": 2,
  "preview_fused_stride": 1,
  "voxel_length": 0.005,
  "sdf_trunc": 0.02
},
"post": {
  "export_mesh": false,
  "export_preview": false
}
```

质量回退：先加 `max_icp_points` / `icp_iterations`，再减 `backproject_stride`。

---

## 5. 复跑对照

```powershell
$env:TSDF_AUTO_EXIT = "1"
# NN
.\build-mingw\tsdf_scan_app.exe .\configs\bench_nn_brute.json
.\build-mingw\tsdf_scan_app.exe .\configs\bench_nn_voxel_hash.json
.\build-mingw\tsdf_scan_app.exe .\configs\bench_nn_brute_dense.json
.\build-mingw\tsdf_scan_app.exe .\configs\bench_nn_voxel_hash_dense.json
# OMP
.\build-mingw\tsdf_scan_app.exe .\configs\bench_icp_omp0.json
.\build-mingw\tsdf_scan_app.exe .\configs\bench_icp_omp1.json
# 投影点到平面 vs nn_point
.\build-mingw\tsdf_scan_app.exe .\configs\bench_icp_proj_plane.json
```

---

## 6. 扫完全局精炼（frame-to-model 批量校正）

**已实现**：边扫仍用帧间 ICP；`slam.global_ba.enabled=true` 时，在扫完后：

1. 导出精炼前网格 → `out_mesh_before`  
2. 冻结当前 TSDF，对已接受帧逐帧 `TrackFrameToModel` 校正位姿  
3. （默认）按新位姿 `Reset` + 重融  
4. 导出精炼后网格 → `out_mesh_after`  
5. 写 `out_perf`（耗时、位姿变化、前后网格规模）

配置：`configs/bench_global_ba.json`。  
复跑：

```powershell
$env:TSDF_AUTO_EXIT = "1"
.\build-mingw\tsdf_scan_app.exe .\configs\bench_global_ba.json
```

### 6.1 前后对照（MinGW Release · `pink_guitar` 60 帧 · `bench_global_ba.json`）

| 指标 | 精炼前 | 精炼后 |
|------|-------:|-------:|
| 网格 verts | **4681** | **4731** |
| 网格 tris | **8808** | **8918** |
| refine_ms | — | **17154** |
| reintegrate_ms | — | **490** |
| mesh extract ms | 69 | 70 |
| mean / max 平移变化 | — | **32.1 / 67.4 mm** |
| mean / max 转角变化 | — | **2.32 / 4.83 deg** |
| 边扫 align 平均 ms | 3.41（含在 wall 内） | 同左 |
| 总 wall_ms | — | **21140**（含 BA） |

60 帧位姿均有更新（`updated=60`）。网格略增密；BA 阶段耗时主要在逐帧 raycast+ICP（`refine_ms`）。

原始：`out/recon_before_ba.ply`、`out/recon_after_ba.ply`、`out/perf_global_ba.txt`。

---

## 7. 后续方案

| 状态 | 方向 | 说明 |
|------|------|------|
| **已实现** | 投影 ICP / 点到平面 | 见 §2.5；`icp_mode=projective_plane` |
| **已实现** | 扫完全局精炼 | 见 §6；相对 TSDF 批量校正 + 可选重融 |
| **已立项、未做** | 边扫 `frame_to_model_icp` | 实时路径改为每帧相对当前 TSDF 跟踪（`slam.backend`）；与帧间 ICP 可切换，需接主路径 |
| **已立项、未做** | 金字塔 ICP | 多分辨率深度：粗层大步长对齐初值，细层收敛；降低大运动 / 丢帧恢复失败率 |
| **已立项、未做** | 稀疏 TSDF 体积 | 按需分配体素块；大场景省内存与 Integrate |
| 低 | GPU 积分 / 构网 | 实时预览网格 |
| 低 | 异步读帧 / 采集解耦 | 系统层 |
| 微 | SIMD / SoA | 排在算法之后 |

**不建议当加速**：乱加 `playback_fps`；边扫每帧 MC；把门控松到几乎不拒。

经验顺序：选对物体尺度 → 体积盒罩住 → 抽稀+哈希+OMP / 投影 ICP → **扫完 BA** → 边扫 frame-to-model / 金字塔 / 稀疏体积 / GPU。
