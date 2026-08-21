// =============================================================================
// Viewer：主线程 OpenGL 预览
// 橙点 = 融合表面；青点 = 当前帧深度；勿在此做 TSDF 重计算。
// =============================================================================

#include "tsdf_recon/viewer.hpp"

#include <GLFW/glfw3.h>
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

namespace tsdf_recon {

PointCloud BackProjectDepth(const FramePacket& frame,
                            const Eigen::Matrix4d& camera_to_world,
                            const Intrinsics& intrinsics,
                            double depth_scale,
                            int stride,
                            double max_depth) {
  // 像素 (u,v) → 相机系点 (x,y,z) → 世界系 R*p+t；有 color 则采样真彩。
  PointCloud cloud;
  const Eigen::Matrix3f R = camera_to_world.block<3, 3>(0, 0).cast<float>();
  const Eigen::Vector3f t = camera_to_world.block<3, 1>(0, 3).cast<float>();
  const float scale = static_cast<float>(depth_scale);
  const float z_max = static_cast<float>(std::max(0.2, max_depth));
  const int step = std::max(1, stride);
  const size_t approx = static_cast<size_t>(frame.depth.width * frame.depth.height) /
                        static_cast<size_t>(step * step);
  cloud.points.reserve(approx);
  const bool use_color = frame.color.width > 0 && frame.color.height > 0 &&
                         frame.color.channels >= 3 &&
                         frame.color.data.size() >=
                             static_cast<size_t>(frame.color.width) *
                                 frame.color.height * frame.color.channels;
  if (use_color) cloud.colors.reserve(approx);
  const float fx = static_cast<float>(intrinsics.fx);
  const float fy = static_cast<float>(intrinsics.fy);
  const float cx = static_cast<float>(intrinsics.cx);
  const float cy = static_cast<float>(intrinsics.cy);
  const int dw = frame.depth.width;
  const int dh = frame.depth.height;
  const int cw = frame.color.width;
  const int ch = frame.color.height;
  const int cc = frame.color.channels;
  for (int v = 0; v < dh; v += step) {
    for (int u = 0; u < dw; u += step) {
      const uint16_t d = frame.depth.At(u, v);
      if (!d) continue;
      const float z = static_cast<float>(d) / scale;
      // 勿写死桌面 1.8m：TUM/房间深度常更远，否则青点几乎被滤光
      if (z < 0.05f || z > z_max) continue;
      Eigen::Vector3f pc((u - cx) / fx * z, (v - cy) / fy * z, z);
      cloud.points.push_back(R * pc + t);
      if (use_color) {
        const int cu = std::min(cw - 1, (u * cw) / std::max(1, dw));
        const int cv = std::min(ch - 1, (v * ch) / std::max(1, dh));
        const size_t idx =
            (static_cast<size_t>(cv) * cw + static_cast<size_t>(cu)) * cc;
        cloud.colors.emplace_back(frame.color.data[idx] / 255.f,
                                  frame.color.data[idx + 1] / 255.f,
                                  frame.color.data[idx + 2] / 255.f);
      }
    }
  }
  return cloud;
}

Viewer::Viewer(int width, int height, const std::string& title) {
  if (!glfwInit()) throw std::runtime_error("glfwInit failed");
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
  window_ = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
  if (!window_) {
    glfwTerminate();
    throw std::runtime_error("glfwCreateWindow failed");
  }
  glfwMakeContextCurrent(window_);
  // 关闭垂直同步：拖拽/融合间隙重绘不被显示器刷新卡住（CPU 未打满时体感卡顿的主因之一）。
  glfwSwapInterval(0);
  SetupGl();
  SetupCallbacks();
  status_ = "ready";
  std::cout << "[Viewer] window opened. F=free  C=follow  V=toggle\n";
  std::cout.flush();
}

Viewer::~Viewer() {
  if (window_) {
    glfwDestroyWindow(window_);
    window_ = nullptr;
  }
  glfwTerminate();
}

void Viewer::SetupGl() {
  glEnable(GL_DEPTH_TEST);
  glPointSize(3.0f);
  glClearColor(0.07f, 0.08f, 0.10f, 1.0f);
}

void Viewer::SetupCallbacks() {
  glfwSetWindowUserPointer(window_, this);
  glfwSetKeyCallback(window_, [](GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS) return;
    auto* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w));
    if (key == GLFW_KEY_C) {
      self->SetViewMode(ViewMode::FollowCamera);
      std::cout << "[Viewer] FOLLOW camera\n";
    } else if (key == GLFW_KEY_F) {
      self->SetViewMode(ViewMode::FreeOrbit);
      std::cout << "[Viewer] FREE orbit\n";
    } else if (key == GLFW_KEY_V || key == GLFW_KEY_TAB) {
      self->ToggleViewMode();
      std::cout << "[Viewer] "
                << (self->GetViewMode() == ViewMode::FollowCamera ? "FOLLOW" : "FREE")
                << "\n";
    }
  });
  glfwSetCursorPosCallback(window_, [](GLFWwindow* w, double x, double y) {
    auto* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w));
    if (self->view_mode_ != ViewMode::FreeOrbit || !self->dragging_) {
      self->last_x_ = x;
      self->last_y_ = y;
      return;
    }
    self->yaw_ += static_cast<float>(x - self->last_x_) * 0.01f;
    self->pitch_ += static_cast<float>(y - self->last_y_) * 0.01f;
    self->last_x_ = x;
    self->last_y_ = y;
    self->pitch_ = std::max(-1.2f, std::min(1.2f, self->pitch_));
  });
  glfwSetMouseButtonCallback(window_, [](GLFWwindow* w, int button, int action, int) {
    auto* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w));
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
      self->dragging_ = (action == GLFW_PRESS);
      if (self->dragging_) glfwGetCursorPos(w, &self->last_x_, &self->last_y_);
    }
  });
  glfwSetScrollCallback(window_, [](GLFWwindow* w, double, double y) {
    auto* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w));
    if (self->view_mode_ != ViewMode::FreeOrbit) return;
    self->dist_ *= (y > 0 ? 0.9f : 1.1f);
    self->dist_ = std::max(0.25f, std::min(40.f, self->dist_));
  });
}

bool Viewer::Alive() const { return window_ && !glfwWindowShouldClose(window_); }
void Viewer::Poll() { glfwPollEvents(); }

void Viewer::Pump() {
  glfwPollEvents();
  // 拖拽轨道时立刻重画一帧，避免等 TSDF/raycast 结束才转得动。
  if (dragging_) Draw();
}

void Viewer::FitFreeOrbitToCloud(const PointCloud& cloud) {
  if (cloud.points.empty()) return;
  Eigen::Vector3f mn = cloud.points[0], mx = cloud.points[0];
  Eigen::Vector3f sum = Eigen::Vector3f::Zero();
  for (const auto& p : cloud.points) {
    mn = mn.cwiseMin(p);
    mx = mx.cwiseMax(p);
    sum += p;
  }
  orbit_center_ = sum / static_cast<float>(cloud.points.size());
  const float radius = 0.5f * (mx - mn).norm();
  dist_ = std::max(0.6f, std::min(40.f, radius * 2.2f + 0.4f));
  orbit_fitted_ = true;
}

void Viewer::SetPointCloud(const PointCloud& cloud) {
  cloud_ = cloud;
  show_mesh_ = false;
  // 房间/数据集场景不在原点：首次有融合点时把自由轨道拉过去
  if (!orbit_fitted_ && view_mode_ == ViewMode::FreeOrbit) {
    FitFreeOrbitToCloud(cloud);
  }
}

void Viewer::SetLiveFrameCloud(const PointCloud& cloud) {
  live_frame_cloud_ = cloud;
  if (!orbit_fitted_ && view_mode_ == ViewMode::FreeOrbit) {
    FitFreeOrbitToCloud(cloud);
  }
}

void Viewer::SetMesh(const TriangleMesh& mesh) {
  mesh_ = mesh;
  show_mesh_ = !mesh.triangles.empty();
  // 终稿网格到来时强制重对焦：边扫点云包围盒与最终网格常不一致
  if (view_mode_ == ViewMode::FreeOrbit && !mesh.vertices.empty()) {
    PointCloud tmp;
    tmp.points = mesh.vertices;
    orbit_fitted_ = false;
    FitFreeOrbitToCloud(tmp);
  }
}

void Viewer::SetLiveCamera(const Eigen::Matrix4d& camera_to_world,
                           bool append_trail) {
  live_c2w_ = camera_to_world;
  has_live_camera_ = true;
  if (!append_trail) return;
  const Eigen::Vector3f o = camera_to_world.block<3, 1>(0, 3).cast<float>();
  if (camera_trail_.empty() || (camera_trail_.back() - o).squaredNorm() > 1e-6f) {
    camera_trail_.push_back(o);
    // 轨迹过长时抽稀，避免拖慢绘制
    if (camera_trail_.size() > 4000) {
      std::vector<Eigen::Vector3f> thinned;
      thinned.reserve(camera_trail_.size() / 2 + 1);
      for (size_t i = 0; i < camera_trail_.size(); i += 2) {
        thinned.push_back(camera_trail_[i]);
      }
      camera_trail_.swap(thinned);
    }
  }
}

void Viewer::ClearCameraTrail() { camera_trail_.clear(); }

void Viewer::SetStatus(const std::string& status) { status_ = status; }
void Viewer::SetViewMode(ViewMode mode) { view_mode_ = mode; }
void Viewer::ToggleViewMode() {
  view_mode_ = (view_mode_ == ViewMode::FollowCamera) ? ViewMode::FreeOrbit
                                                      : ViewMode::FollowCamera;
}

void Viewer::ApplyCamera() {
  int w = 0, h = 0;
  glfwGetFramebufferSize(window_, &w, &h);
  glViewport(0, 0, w, h);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

  glMatrixMode(GL_PROJECTION);
  glLoadIdentity();
  const float aspect = h > 0 ? static_cast<float>(w) / static_cast<float>(h) : 1.f;
  const float fovy = 50.f * 3.14159265f / 180.f;
  const float f = 1.f / std::tan(fovy * 0.5f);
  const float near_p = 0.05f, far_p = 50.f;  // 房间级 TUM 等，远裁勿太近
  float proj[16] = {f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0,
                    (far_p + near_p) / (near_p - far_p), -1, 0, 0,
                    (2 * far_p * near_p) / (near_p - far_p), 0};
  glLoadMatrixf(proj);

  glMatrixMode(GL_MODELVIEW);
  glLoadIdentity();

  if (view_mode_ == ViewMode::FollowCamera && has_live_camera_) {
    Eigen::Matrix4f w2c = live_c2w_.inverse().cast<float>();
    Eigen::Matrix4f cvt = Eigen::Matrix4f::Identity();
    cvt(1, 1) = -1.f;
    cvt(2, 2) = -1.f;
    Eigen::Matrix4f mv = cvt * w2c;
    float m[16];
    for (int c = 0; c < 4; ++c)
      for (int r = 0; r < 4; ++r) m[c * 4 + r] = mv(r, c);
    glLoadMatrixf(m);
  } else {
    const float cy = std::cos(yaw_), sy = std::sin(yaw_);
    const float cp = std::cos(pitch_), sp = std::sin(pitch_);
    // 绕 orbit_center_ 转（数据集场景常不在世界原点）
    Eigen::Vector3f offset(dist_ * cy * cp, dist_ * sy * cp, dist_ * sp);
    Eigen::Vector3f eye = orbit_center_ + offset;
    Eigen::Vector3f center = orbit_center_;
    Eigen::Vector3f up(0, 0, 1);
    Eigen::Vector3f fdir = (center - eye).normalized();
    Eigen::Vector3f s = fdir.cross(up).normalized();
    Eigen::Vector3f u = s.cross(fdir);
    float mv[16] = {s.x(), u.x(), -fdir.x(), 0, s.y(), u.y(), -fdir.y(), 0,
                    s.z(), u.z(), -fdir.z(), 0, 0, 0, 0, 1};
    glLoadMatrixf(mv);
    glTranslatef(-eye.x(), -eye.y(), -eye.z());
  }
}

void Viewer::DrawPoints() const {
  // 顶点数组绘制；过密时抽稀，避免拖拽时 GPU/驱动卡顿。
  auto draw_cloud = [](const PointCloud& cloud, float r, float g, float b, float size,
                       size_t max_pts) {
    if (cloud.points.empty()) return;
    const size_t n = cloud.points.size();
    const size_t step = std::max<size_t>(1, n / std::max<size_t>(1, max_pts));
    const bool per_vert = cloud.colors.size() == n;
    glPointSize(size);
    glBegin(GL_POINTS);
    for (size_t i = 0; i < n; i += step) {
      if (per_vert) {
        const auto& c = cloud.colors[i];
        glColor3f(c.x(), c.y(), c.z());
      } else {
        glColor3f(r, g, b);
      }
      const auto& p = cloud.points[i];
      glVertex3f(p.x(), p.y(), p.z());
    }
    glEnd();
  };

  // 融合表面（假色橙 / 真彩）；当前帧（假色青 / 真彩）。
  draw_cloud(cloud_, 1.0f, 0.72f, 0.25f, 3.0f, 25000);
  draw_cloud(live_frame_cloud_, 0.25f, 0.95f, 0.95f, 2.0f, 12000);
}

void Viewer::DrawMesh() const {
  // 双面填充 + 线框：避免法线朝向导致「一片黑/像坏了」
  glDisable(GL_CULL_FACE);
  glEnable(GL_POLYGON_OFFSET_FILL);
  glPolygonOffset(1.f, 1.f);
  const bool per_vert =
      mesh_.colors.size() == mesh_.vertices.size() && !mesh_.colors.empty();
  glBegin(GL_TRIANGLES);
  for (const auto& t : mesh_.triangles) {
    const auto& a = mesh_.vertices[t.x()];
    const auto& b = mesh_.vertices[t.y()];
    const auto& c = mesh_.vertices[t.z()];
    Eigen::Vector3f n = (b - a).cross(c - a);
    if (n.squaredNorm() > 1e-12f) n.normalize();
    const float shade = 0.45f + 0.55f * std::abs(n.z());
    auto emit = [&](int vi, const Eigen::Vector3f& p) {
      if (per_vert) {
        const auto& col = mesh_.colors[static_cast<size_t>(vi)];
        glColor3f(col.x() * shade, col.y() * shade, col.z() * shade);
      } else {
        glColor3f(0.55f * shade + 0.25f, 0.60f * shade + 0.25f,
                  0.70f * shade + 0.28f);
      }
      glVertex3f(p.x(), p.y(), p.z());
    };
    emit(t.x(), a);
    emit(t.y(), b);
    emit(t.z(), c);
  }
  glEnd();
  glDisable(GL_POLYGON_OFFSET_FILL);

  glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
  glLineWidth(1.0f);
  glColor3f(0.15f, 0.18f, 0.22f);
  glBegin(GL_TRIANGLES);
  for (const auto& t : mesh_.triangles) {
    const auto& a = mesh_.vertices[t.x()];
    const auto& b = mesh_.vertices[t.y()];
    const auto& c = mesh_.vertices[t.z()];
    glVertex3f(a.x(), a.y(), a.z());
    glVertex3f(b.x(), b.y(), b.z());
    glVertex3f(c.x(), c.y(), c.z());
  }
  glEnd();
  glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
}

void Viewer::DrawVirtualCamera() const {
  // 跟随模式下观察者就是扫描相机，视锥叠在眼前看不见；只在自由轨道画虚拟相机。
  if (!has_live_camera_ || view_mode_ == ViewMode::FollowCamera) return;

  const Eigen::Vector3f o = live_c2w_.block<3, 1>(0, 3).cast<float>();
  const Eigen::Matrix3f R = live_c2w_.block<3, 3>(0, 0).cast<float>();

  auto line = [](const Eigen::Vector3f& a, const Eigen::Vector3f& b) {
    glVertex3f(a.x(), a.y(), a.z());
    glVertex3f(b.x(), b.y(), b.z());
  };

  // 相机轨迹（黄）
  if (camera_trail_.size() >= 2) {
    glLineWidth(2.0f);
    glColor3f(1.0f, 0.85f, 0.2f);
    glBegin(GL_LINE_STRIP);
    for (const auto& p : camera_trail_) glVertex3f(p.x(), p.y(), p.z());
    glEnd();
  }

  // 相机坐标系 RGB 轴（世界系下当前姿态）
  const float axis_len = 0.18f;
  glLineWidth(3.0f);
  glBegin(GL_LINES);
  glColor3f(1.0f, 0.15f, 0.15f);
  line(o, o + R * Eigen::Vector3f(axis_len, 0, 0));  // X 右
  glColor3f(0.2f, 1.0f, 0.25f);
  line(o, o + R * Eigen::Vector3f(0, axis_len, 0));  // Y 下（图像坐标）或上，依约定
  glColor3f(0.25f, 0.55f, 1.0f);
  line(o, o + R * Eigen::Vector3f(0, 0, axis_len));  // Z 光轴朝前
  glEnd();

  // 视锥（绿）：光心 → 近平面四角
  const float z = 0.22f, x = 0.14f, y = 0.10f;
  const Eigen::Vector3f c0 = o + R * Eigen::Vector3f(-x, -y, z);
  const Eigen::Vector3f c1 = o + R * Eigen::Vector3f(x, -y, z);
  const Eigen::Vector3f c2 = o + R * Eigen::Vector3f(x, y, z);
  const Eigen::Vector3f c3 = o + R * Eigen::Vector3f(-x, y, z);
  glLineWidth(2.0f);
  glColor3f(0.25f, 1.0f, 0.55f);
  glBegin(GL_LINES);
  line(o, c0); line(o, c1); line(o, c2); line(o, c3);
  line(c0, c1); line(c1, c2); line(c2, c3); line(c3, c0);
  glEnd();
  glLineWidth(1.0f);

  // 光心高亮点
  glPointSize(10.0f);
  glColor3f(1.0f, 1.0f, 0.3f);
  glBegin(GL_POINTS);
  glVertex3f(o.x(), o.y(), o.z());
  glEnd();
  glPointSize(3.0f);
}

void Viewer::DrawHud() const {
  const char* mode =
      (view_mode_ == ViewMode::FollowCamera) ? "FOLLOW" : "FREE";
  std::string cam;
  if (has_live_camera_) {
    const Eigen::Vector3d t = live_c2w_.block<3, 1>(0, 3);
    char buf[96];
    std::snprintf(buf, sizeof(buf), " cam(%.2f,%.2f,%.2f)", t.x(), t.y(), t.z());
    cam = buf;
  }
  const bool fused_rgb = cloud_.colors.size() == cloud_.points.size() &&
                         !cloud_.points.empty();
  const bool frame_rgb = live_frame_cloud_.colors.size() ==
                             live_frame_cloud_.points.size() &&
                         !live_frame_cloud_.points.empty();
  std::string legend = " | ";
  legend += fused_rgb ? "rgb=fused" : "orange=fused";
  legend += " ";
  legend += frame_rgb ? "rgb=frame" : "cyan=frame";
  legend += " mesh green=cam | C/F/V";
  std::string title =
      "TSDF Live | " + std::string(mode) + cam + " | " + status_ + legend;
  glfwSetWindowTitle(window_, title.c_str());
}

void Viewer::Draw() {
  ApplyCamera();
  // 世界坐标轴（原点）
  glBegin(GL_LINES);
  glColor3f(1, 0.2f, 0.2f); glVertex3f(0, 0, 0); glVertex3f(0.1f, 0, 0);
  glColor3f(0.2f, 1, 0.2f); glVertex3f(0, 0, 0); glVertex3f(0, 0.1f, 0);
  glColor3f(0.2f, 0.4f, 1); glVertex3f(0, 0, 0); glVertex3f(0, 0, 0.1f);
  glEnd();

  // 终稿网格与融合点可同时画：避免「一切换就只剩怪网格」
  if (show_mesh_ && !mesh_.triangles.empty()) DrawMesh();
  DrawPoints();
  DrawVirtualCamera();
  DrawHud();
  glfwSwapBuffers(window_);
}

void Viewer::RunUntilClosed() {
  if (view_mode_ == ViewMode::FollowCamera) SetViewMode(ViewMode::FreeOrbit);
  while (Alive()) {
    Poll();
    Draw();
  }
}

}  // namespace tsdf_recon
