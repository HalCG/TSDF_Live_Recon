#pragma once

#include "tsdf_recon/types.hpp"
#include <string>

namespace tsdf_recon {

// ---------------------------------------------------------------------------
// 配置：磁盘 RGB-D 边扫融合
//   位姿：pose_source=dataset（真值 poses.txt，当前默认）| slam（预留，方案另定）
// ★ 字段说明：docs/config-reference.md
// ---------------------------------------------------------------------------

struct SlamConfig {
  bool enabled = false;  // 仅 pose_source=slam 时有意义
  // frame_to_frame_icp：当前帧↔上一合格帧（主路径）
  // frame_to_model_icp：边扫时相对 TSDF 跟踪（已立项，主路径未接）
  std::string backend = "frame_to_frame_icp";
  // 扫完：相对当前 TSDF 批量校正已接受帧位姿，可选重融（见 GlobalRefine / scan_app）
  bool global_ba_enabled = false;
  std::string global_ba_trigger = "on_scan_end";
  bool reintegrate_tsdf = true;
  // 全局精炼前后网格（enabled 时强制写出，便于对照）
  std::string out_mesh_before_ba = "out/recon_before_ba.ply";
  std::string out_mesh_after_ba = "out/recon_after_ba.ply";
  std::string out_perf_ba = "out/perf_global_ba.txt";
  // 兼容旧字段；帧间对应点最大距离用 max_corr_dist
  double max_depth_diff = 0.05;
  double max_corr_dist = 0.05;     // ICP 对应点最大距离（米）
  int min_correspondences = 80;    // 质量门控：最少对应点数
  double min_inlier_ratio = 0.35;  // 内点比例
  double max_rmse = 0.02;          // 对齐残差 RMSE（米）
  double max_step_trans = 0.12;    // 相对上一合格帧最大平移（米）
  double max_step_rot_deg = 12.0;  // 相对上一合格帧最大转角（度）
  int backproject_stride = 2;      // ICP 用深度反投影抽稀（1=最密）
  int icp_iterations = 8;          // 帧间 ICP 迭代次数（越大越慢）
  int max_icp_points = 2000;       // ICP 源/目标点云上限（加速最近邻）
  // 最近邻后端：voxel_hash（默认）| brute（暴力，对照基准）；仅 icp_mode=nn_point 使用
  std::string nn_backend = "voxel_hash";
  // ICP 找对应内层 OpenMP；false=串行对照（与 nn_backend / icp_mode 可正交对比）
  bool icp_omp = true;
  // nn_point：3D NN + 点到点 Kabsch；projective_plane：深度投影对应 + 点到平面
  std::string icp_mode = "nn_point";
};

struct FusionConfig {
  double voxel_length = 0.01;
  double sdf_trunc = 0.04;
  double depth_scale = 1000.0;
  double depth_trunc = 3.5;
  int preview_every_n = 5;       // 橙点预览间隔
  int preview_mesh_every_n = 0;  // 粗三角网预览间隔（0=关闭；>0 时 cell_stride=2 Surface Nets）
  int preview_depth_stride = 2;  // 当前帧深度反投影抽稀（1=最密）
  int preview_fused_stride = 1;  // 融合表面抽稀（1=最密）
  bool integrate_color = false;  // true：体积存 RGB，融合点云/网格可带顶点色
  double volume_min_x = -0.5;
  double volume_min_y = -0.5;
  double volume_min_z = -0.2;
  double volume_max_x = 3.0;
  double volume_max_y = 2.5;
  double volume_max_z = 3.5;
};

struct PostProcessConfig {
  bool remove_degenerate = true;
  bool compute_normals = true;
  bool simplify = false;
  double target_triangle_ratio = 0.45;
  std::string out_mesh = "out/recon.ply";
  std::string out_preview_cloud = "out/fusion_preview.ply";
  bool export_mesh = false;     // false：只窗口显示终稿，不写盘
  bool export_preview = false;  // false：不导出融合预览点云
  std::string mesh_backend = "marching_cubes";
  int poisson_depth = 10;
  double poisson_voxel_mm = 0.8;
  double poisson_trim = 5.0;
  double poisson_scale = 1.05;
  bool poisson_repair_holes = true;
};

struct AppConfig {
  // 必填：RGB-D 序列根目录（模拟结构光按帧喂数）
  std::string dataset_dir;
  // dataset = 读 poses.txt 真值；slam = 运行时估位姿（当前占位 ICP，方案另定）
  std::string pose_source = "dataset";
  Intrinsics intrinsics;
  FusionConfig fusion;
  SlamConfig slam;
  PostProcessConfig post;
  std::string window_title = "TSDF Live Scan";
  int window_width = 1280;
  int window_height = 800;
  // 模拟相机帧率（Hz）；>0 时 sleep_until 对齐节拍
  double playback_fps = 10.0;
  // 仅 playback_fps==0 时：处理后固定再睡
  double scan_frame_delay_sec = 0.0;
  std::string view_mode = "follow";  // follow | free
};

AppConfig MakeDefaultConfig();
AppConfig LoadConfigFromJsonFile(const std::string& path);
void PrintConfigSummary(const AppConfig& cfg);

}  // namespace tsdf_recon
