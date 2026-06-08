#pragma once

#include "tsdf_recon/types.hpp"

#include <string>
#include <vector>

struct GLFWwindow;

namespace tsdf_recon {

// 观察模式：跟随扫描相机，或自由轨道（鼠标拖拽）。
enum class ViewMode {
  FollowCamera,
  FreeOrbit,
};

// ---------------------------------------------------------------------------
// 简易 OpenGL 查看器（GLFW 2.1 固定管线）
//
// 必须在主线程创建/使用。颜色约定：
//   橙点 = 融合 TSDF 表面预览
//   青点 = 当前帧深度反投影
//   绿视锥 + RGB 轴 = 当前扫描相机世界位姿（虚拟相机，自由视角下可见）
//   黄线 = 相机轨迹
// 快捷键：F 自由轨道 / C 跟随 / V 或 Tab 切换。
// ---------------------------------------------------------------------------
class Viewer {
 public:
  Viewer(int width, int height, const std::string& title);
  ~Viewer();

  bool Alive() const;
  void Poll();
  // 处理事件；拖拽中立刻重绘，避免融合间隙窗口假死。
  void Pump();
  bool IsDragging() const { return dragging_; }
  void SetPointCloud(const PointCloud& cloud);       // 融合预览
  void SetLiveFrameCloud(const PointCloud& cloud);   // 当前帧
  void SetMesh(const TriangleMesh& mesh);
  void SetLiveCamera(const Eigen::Matrix4d& camera_to_world,
                     bool append_trail = true);
  void ClearCameraTrail();
  void SetStatus(const std::string& status);
  void SetViewMode(ViewMode mode);
  ViewMode GetViewMode() const { return view_mode_; }
  void ToggleViewMode();
  void Draw();
  void RunUntilClosed();
  GLFWwindow* Handle() const { return window_; }

 private:
  void SetupGl();
  void SetupCallbacks();
  void ApplyCamera();
  void DrawPoints() const;
  void DrawMesh() const;
  void DrawVirtualCamera() const;
  void DrawHud() const;
  // 自由轨道：用点云包围盒把观察中心/距离拉到场景上（避免死盯世界原点）
  void FitFreeOrbitToCloud(const PointCloud& cloud);

  GLFWwindow* window_ = nullptr;
  PointCloud cloud_;
  PointCloud live_frame_cloud_;
  TriangleMesh mesh_;
  bool show_mesh_ = false;
  ViewMode view_mode_ = ViewMode::FreeOrbit;
  Eigen::Matrix4d live_c2w_ = Eigen::Matrix4d::Identity();
  bool has_live_camera_ = false;
  std::vector<Eigen::Vector3f> camera_trail_;  // 相机光心轨迹（世界系）
  std::string status_;
  float yaw_ = 0.8f;
  float pitch_ = 0.45f;
  float dist_ = 0.9f;
  Eigen::Vector3f orbit_center_{0.f, 0.f, 0.06f};  // 自由轨道看向的点（可跟场景走）
  bool orbit_fitted_ = false;  // 是否已按点云自动对过焦
  double last_x_ = 0.0;
  double last_y_ = 0.0;
  bool dragging_ = false;
};

// 深度图反投影到世界系点云；stride>1 抽稀（UI 用）。
// z = depth_raw / depth_scale（米）；过滤 z 不在 (0.05, max_depth] 的像素。
PointCloud BackProjectDepth(const FramePacket& frame,
                            const Eigen::Matrix4d& camera_to_world,
                            const Intrinsics& intrinsics,
                            double depth_scale,
                            int stride = 4,
                            double max_depth = 5.0);

}  // namespace tsdf_recon
