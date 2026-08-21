// =============================================================================
// 配置加载（故意不用完整 JSON 库，便于 MinGW/轻量依赖）
//
// 用正则按键取值；嵌套对象用 ExtractObject 匹配 `"key" : { ... }`。
// 支持 JSONC 风格行注释：行内 // 之后忽略（先 StripLineComments 再解析）。
// =============================================================================

#include "tsdf_recon/config.hpp"

#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace tsdf_recon {
namespace {

std::string ReadFile(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("Failed to open config: " + path);
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

std::string StripLineComments(const std::string& text) {
  std::string out;
  out.reserve(text.size());
  bool in_string = false;
  bool escape = false;
  for (size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (in_string) {
      out.push_back(c);
      if (escape) {
        escape = false;
      } else if (c == '\\') {
        escape = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
      out.push_back(c);
      continue;
    }
    if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
      while (i < text.size() && text[i] != '\n') ++i;
      if (i < text.size()) out.push_back('\n');
      continue;
    }
    out.push_back(c);
  }
  return out;
}

bool LookupBool(const std::string& text, const std::string& key, bool fallback) {
  std::regex re("\"" + key + "\"\\s*:\\s*(true|false)");
  std::smatch m;
  if (std::regex_search(text, m, re)) {
    return m[1] == "true";
  }
  return fallback;
}

double LookupNumber(const std::string& text, const std::string& key, double fallback) {
  std::regex re("\"" + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)");
  std::smatch m;
  if (std::regex_search(text, m, re)) {
    return std::stod(m[1]);
  }
  return fallback;
}

int LookupInt(const std::string& text, const std::string& key, int fallback) {
  return static_cast<int>(LookupNumber(text, key, fallback));
}

std::string LookupString(const std::string& text, const std::string& key,
                         const std::string& fallback) {
  std::regex re("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
  std::smatch m;
  if (std::regex_search(text, m, re)) {
    return m[1];
  }
  return fallback;
}

std::string ExtractObject(const std::string& text, const std::string& key) {
  std::regex re("\"" + key + "\"\\s*:\\s*\\{");
  std::smatch m;
  if (!std::regex_search(text, m, re)) {
    return {};
  }
  const auto brace = static_cast<size_t>(m.position(0) + m.length(0) - 1);
  int depth = 0;
  for (size_t i = brace; i < text.size(); ++i) {
    if (text[i] == '{') ++depth;
    if (text[i] == '}') {
      --depth;
      if (depth == 0) {
        return text.substr(brace, i - brace + 1);
      }
    }
  }
  return {};
}

}  // namespace

AppConfig MakeDefaultConfig() {
  return AppConfig{};
}

AppConfig LoadConfigFromJsonFile(const std::string& path) {
  AppConfig cfg = MakeDefaultConfig();
  const std::string text = StripLineComments(ReadFile(path));

  // 兼容旧字段 pose_mode：slam→估位姿；其余视为 dataset 真值
  const std::string pose_mode_legacy = LookupString(text, "pose_mode", "");
  cfg.pose_source = LookupString(text, "pose_source", cfg.pose_source);
  if (!pose_mode_legacy.empty() && LookupString(text, "pose_source", "").empty()) {
    cfg.pose_source = (pose_mode_legacy == "slam") ? "slam" : "dataset";
  }
  if (cfg.pose_source != "dataset" && cfg.pose_source != "slam") {
    throw std::runtime_error(
        "pose_source 仅支持 \"dataset\"（真值 poses.txt）或 \"slam\"（估位姿预留）");
  }

  cfg.dataset_dir = LookupString(text, "dataset_dir", cfg.dataset_dir);
  cfg.window_title = LookupString(text, "window_title", cfg.window_title);
  cfg.window_width = LookupInt(text, "window_width", cfg.window_width);
  cfg.window_height = LookupInt(text, "window_height", cfg.window_height);
  cfg.playback_fps = LookupNumber(text, "playback_fps", cfg.playback_fps);
  cfg.scan_frame_delay_sec =
      LookupNumber(text, "scan_frame_delay_sec", cfg.scan_frame_delay_sec);
  cfg.view_mode = LookupString(text, "view_mode", cfg.view_mode);

  const std::string intr = ExtractObject(text, "intrinsics");
  if (!intr.empty()) {
    cfg.intrinsics.width = LookupInt(intr, "width", cfg.intrinsics.width);
    cfg.intrinsics.height = LookupInt(intr, "height", cfg.intrinsics.height);
    cfg.intrinsics.fx = LookupNumber(intr, "fx", cfg.intrinsics.fx);
    cfg.intrinsics.fy = LookupNumber(intr, "fy", cfg.intrinsics.fy);
    cfg.intrinsics.cx = LookupNumber(intr, "cx", cfg.intrinsics.cx);
    cfg.intrinsics.cy = LookupNumber(intr, "cy", cfg.intrinsics.cy);
  }

  const std::string fus = ExtractObject(text, "fusion");
  if (!fus.empty()) {
    cfg.fusion.voxel_length = LookupNumber(fus, "voxel_length", cfg.fusion.voxel_length);
    cfg.fusion.sdf_trunc = LookupNumber(fus, "sdf_trunc", cfg.fusion.sdf_trunc);
    cfg.fusion.depth_scale = LookupNumber(fus, "depth_scale", cfg.fusion.depth_scale);
    cfg.fusion.depth_trunc = LookupNumber(fus, "depth_trunc", cfg.fusion.depth_trunc);
    cfg.fusion.preview_every_n =
        LookupInt(fus, "preview_every_n", cfg.fusion.preview_every_n);
    cfg.fusion.preview_mesh_every_n =
        LookupInt(fus, "preview_mesh_every_n", cfg.fusion.preview_mesh_every_n);
    cfg.fusion.preview_depth_stride =
        LookupInt(fus, "preview_depth_stride", cfg.fusion.preview_depth_stride);
    cfg.fusion.preview_fused_stride =
        LookupInt(fus, "preview_fused_stride", cfg.fusion.preview_fused_stride);
    cfg.fusion.integrate_color =
        LookupBool(fus, "integrate_color", cfg.fusion.integrate_color);
    cfg.fusion.volume_min_x = LookupNumber(fus, "volume_min_x", cfg.fusion.volume_min_x);
    cfg.fusion.volume_min_y = LookupNumber(fus, "volume_min_y", cfg.fusion.volume_min_y);
    cfg.fusion.volume_min_z = LookupNumber(fus, "volume_min_z", cfg.fusion.volume_min_z);
    cfg.fusion.volume_max_x = LookupNumber(fus, "volume_max_x", cfg.fusion.volume_max_x);
    cfg.fusion.volume_max_y = LookupNumber(fus, "volume_max_y", cfg.fusion.volume_max_y);
    cfg.fusion.volume_max_z = LookupNumber(fus, "volume_max_z", cfg.fusion.volume_max_z);
  }

  const std::string slam = ExtractObject(text, "slam");
  if (!slam.empty()) {
    cfg.slam.enabled = LookupBool(slam, "enabled", cfg.slam.enabled);
    cfg.slam.backend = LookupString(slam, "backend", cfg.slam.backend);
    cfg.slam.max_depth_diff =
        LookupNumber(slam, "max_depth_diff", cfg.slam.max_depth_diff);
    cfg.slam.max_corr_dist =
        LookupNumber(slam, "max_corr_dist", cfg.slam.max_corr_dist);
    // 未写 max_corr_dist 时沿用 max_depth_diff
    if (LookupNumber(slam, "max_corr_dist", -1.0) < 0.0) {
      cfg.slam.max_corr_dist = cfg.slam.max_depth_diff;
    }
    cfg.slam.min_correspondences =
        LookupInt(slam, "min_correspondences", cfg.slam.min_correspondences);
    cfg.slam.min_inlier_ratio =
        LookupNumber(slam, "min_inlier_ratio", cfg.slam.min_inlier_ratio);
    cfg.slam.max_rmse = LookupNumber(slam, "max_rmse", cfg.slam.max_rmse);
    cfg.slam.max_step_trans =
        LookupNumber(slam, "max_step_trans", cfg.slam.max_step_trans);
    cfg.slam.max_step_rot_deg =
        LookupNumber(slam, "max_step_rot_deg", cfg.slam.max_step_rot_deg);
    cfg.slam.backproject_stride =
        LookupInt(slam, "backproject_stride", cfg.slam.backproject_stride);
    cfg.slam.icp_iterations =
        LookupInt(slam, "icp_iterations", cfg.slam.icp_iterations);
    cfg.slam.max_icp_points =
        LookupInt(slam, "max_icp_points", cfg.slam.max_icp_points);
    cfg.slam.nn_backend = LookupString(slam, "nn_backend", cfg.slam.nn_backend);
    cfg.slam.icp_omp = LookupBool(slam, "icp_omp", cfg.slam.icp_omp);
    cfg.slam.icp_mode = LookupString(slam, "icp_mode", cfg.slam.icp_mode);
    const std::string gba = ExtractObject(slam, "global_ba");
    if (!gba.empty()) {
      cfg.slam.global_ba_enabled = LookupBool(gba, "enabled", cfg.slam.global_ba_enabled);
      cfg.slam.global_ba_trigger =
          LookupString(gba, "trigger", cfg.slam.global_ba_trigger);
      cfg.slam.reintegrate_tsdf =
          LookupBool(gba, "reintegrate_tsdf", cfg.slam.reintegrate_tsdf);
      cfg.slam.out_mesh_before_ba =
          LookupString(gba, "out_mesh_before", cfg.slam.out_mesh_before_ba);
      cfg.slam.out_mesh_after_ba =
          LookupString(gba, "out_mesh_after", cfg.slam.out_mesh_after_ba);
      cfg.slam.out_perf_ba =
          LookupString(gba, "out_perf", cfg.slam.out_perf_ba);
    }
  }
  if (cfg.pose_source == "slam") {
    cfg.slam.enabled = true;
  }

  const std::string post = ExtractObject(text, "post");
  if (!post.empty()) {
    cfg.post.remove_degenerate =
        LookupBool(post, "remove_degenerate", cfg.post.remove_degenerate);
    cfg.post.compute_normals =
        LookupBool(post, "compute_normals", cfg.post.compute_normals);
    cfg.post.simplify = LookupBool(post, "simplify", cfg.post.simplify);
    cfg.post.target_triangle_ratio =
        LookupNumber(post, "target_triangle_ratio", cfg.post.target_triangle_ratio);
    cfg.post.out_mesh = LookupString(post, "out_mesh", cfg.post.out_mesh);
    cfg.post.out_preview_cloud =
        LookupString(post, "out_preview_cloud", cfg.post.out_preview_cloud);
    cfg.post.export_mesh = LookupBool(post, "export_mesh", cfg.post.export_mesh);
    cfg.post.export_preview =
        LookupBool(post, "export_preview", cfg.post.export_preview);
    cfg.post.mesh_backend = LookupString(post, "mesh_backend", cfg.post.mesh_backend);
    cfg.post.poisson_depth = LookupInt(post, "poisson_depth", cfg.post.poisson_depth);
    cfg.post.poisson_voxel_mm =
        LookupNumber(post, "poisson_voxel_mm", cfg.post.poisson_voxel_mm);
    cfg.post.poisson_trim =
        LookupNumber(post, "poisson_trim", cfg.post.poisson_trim);
    cfg.post.poisson_scale =
        LookupNumber(post, "poisson_scale", cfg.post.poisson_scale);
    cfg.post.poisson_repair_holes =
        LookupBool(post, "poisson_repair_holes", cfg.post.poisson_repair_holes);
  }

  if (cfg.dataset_dir.empty()) {
    throw std::runtime_error(
        "dataset_dir 必填：指向 RGB-D 序列根目录（见 configs/live_scan.json）");
  }

  return cfg;
}

void PrintConfigSummary(const AppConfig& cfg) {
  std::cout << "=== TSDF Live Scan Config ===\n"
            << "dataset_dir: " << cfg.dataset_dir << "\n"
            << "pose_source: " << cfg.pose_source
            << (cfg.pose_source == "dataset" ? " (GT poses.txt)" : " (estimate)")
            << "\n"
            << "playback_fps: " << cfg.playback_fps
            << "  scan_frame_delay_sec: " << cfg.scan_frame_delay_sec << "\n"
            << "view_mode: " << cfg.view_mode << "\n"
            << "fusion.voxel_length: " << cfg.fusion.voxel_length
            << "  sdf_trunc: " << cfg.fusion.sdf_trunc << "\n"
            << "fusion.preview_every_n: " << cfg.fusion.preview_every_n
            << "  preview_mesh_every_n: " << cfg.fusion.preview_mesh_every_n << "\n"
            << "slam.backend: " << cfg.slam.backend
            << "  icp_mode: " << cfg.slam.icp_mode
            << "  nn_backend: " << cfg.slam.nn_backend
            << "  icp_omp: " << std::boolalpha << cfg.slam.icp_omp
            << "  global_ba: " << cfg.slam.global_ba_enabled
            << "  reintegrate: " << cfg.slam.reintegrate_tsdf << "\n"
            << "post.mesh_backend: " << cfg.post.mesh_backend
            << "  out_mesh: " << cfg.post.out_mesh << "\n"
            << "fusion.integrate_color: " << cfg.fusion.integrate_color << "\n";
}

}  // namespace tsdf_recon
