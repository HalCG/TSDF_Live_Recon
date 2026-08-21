// =============================================================================
// 图像与 PLY I/O
//
// 功能概览
//   - 彩色 / 深度图的读、写（stb）
//   - 点云 / 三角网导出为 ASCII PLY
//
// 使用场景
//   1) 数据集回放：Dataset 用 LoadColorImage / LoadDepthImage16 按帧加载
//   2) 合成序列落盘：save_sequence=true 时 SaveColor / SaveDepth，目录布局
//      与 README 数据约定一致，可供 Dataset 回放
//   3) 重建结果：SavePointCloudPly / SaveMeshPly 写出 out/*.ply
//
// 与融合的关系
//   - 默认实时扫描不调用 Save 彩色/深度；TSDF 只吃内存里的 FramePacket.depth
//   - 彩色：真彩点云 / integrate_color 体积色；无多视角贴图
// =============================================================================

#include "tsdf_recon/image_io.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;

namespace tsdf_recon {

bool LoadColorImage(const std::string& path, ImageU8& out) {
  // 数据集 color/00000.jpg 等 → FramePacket.color（可选显示/着色）
  int w = 0, h = 0, c = 0;
  unsigned char* data = stbi_load(path.c_str(), &w, &h, &c, 3);
  if (!data) return false;
  out.width = w;
  out.height = h;
  out.channels = 3;
  out.data.assign(data, data + w * h * 3);
  stbi_image_free(data);
  return true;
}

bool LoadDepthImage16(const std::string& path, ImageU16& out) {
  // 数据集 depth/*.png（16bit）→ 融合用的测量深度
  int w = 0, h = 0, c = 0;
  // 尽量按 16 位灰度加载（毫米深度常见存成 16bit PNG）
  stbi_us* data = stbi_load_16(path.c_str(), &w, &h, &c, 1);
  if (!data) return false;
  out.width = w;
  out.height = h;
  out.data.resize(static_cast<size_t>(w) * h);
  for (int i = 0; i < w * h; ++i) out.data[i] = data[i];
  stbi_image_free(data);
  return true;
}

bool SaveColorImage(const std::string& path, const ImageU8& img) {
  // 场景：SyntheticScanner::SaveSequence 写 color/%05d.jpg
  // 目的：落盘后可当普通 RGB-D 数据集回放；肉眼检查合成着色
  fs::create_directories(fs::path(path).parent_path());
  if (path.size() >= 4 && path.substr(path.size() - 4) == ".png") {
    return stbi_write_png(path.c_str(), img.width, img.height, img.channels,
                          img.data.data(), img.width * img.channels) != 0;
  }
  return stbi_write_jpg(path.c_str(), img.width, img.height, img.channels,
                        img.data.data(), 90) != 0;
}

bool SaveDepthImage16(const std::string& path, const ImageU16& img) {
  // 场景：SaveSequence 写 depth/%05d.png（预览）+ .u16（完整深度）
  // stbi_write_png 只支持 8 位：PNG 仅供预览；精确值在 path.u16
  fs::create_directories(fs::path(path).parent_path());
  std::vector<unsigned char> bytes(img.data.size() * 2);
  for (size_t i = 0; i < img.data.size(); ++i) {
    bytes[2 * i] = static_cast<unsigned char>(img.data[i] & 0xff);
    bytes[2 * i + 1] = static_cast<unsigned char>((img.data[i] >> 8) & 0xff);
  }
  std::ofstream raw(path + ".u16", std::ios::binary);
  raw.write(reinterpret_cast<const char*>(img.data.data()),
            static_cast<std::streamsize>(img.data.size() * sizeof(uint16_t)));
  std::vector<uint8_t> preview(img.data.size());
  for (size_t i = 0; i < img.data.size(); ++i) {
    preview[i] = static_cast<uint8_t>(std::min<int>(255, img.data[i] / 32));
  }
  return stbi_write_png(path.c_str(), img.width, img.height, 1, preview.data(),
                        img.width) != 0;
}

bool SavePointCloudPly(const std::string& path, const PointCloud& cloud) {
  // 场景：扫完导出 fusion 预览点云（post.out_preview_cloud）
  fs::create_directories(fs::path(path).parent_path());
  std::ofstream ofs(path);
  if (!ofs) return false;
  const bool with_color = cloud.colors.size() == cloud.points.size() &&
                          !cloud.points.empty();
  ofs << "ply\nformat ascii 1.0\n";
  ofs << "element vertex " << cloud.points.size() << "\n";
  ofs << "property float x\nproperty float y\nproperty float z\n";
  if (with_color) {
    ofs << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
  }
  ofs << "end_header\n";
  ofs.setf(std::ios::fixed);
  ofs.precision(6);
  for (size_t i = 0; i < cloud.points.size(); ++i) {
    const auto& p = cloud.points[i];
    ofs << p.x() << ' ' << p.y() << ' ' << p.z();
    if (with_color) {
      const auto& c = cloud.colors[i];
      const int r = std::max(0, std::min(255, static_cast<int>(c.x() * 255.f + 0.5f)));
      const int g = std::max(0, std::min(255, static_cast<int>(c.y() * 255.f + 0.5f)));
      const int b = std::max(0, std::min(255, static_cast<int>(c.z() * 255.f + 0.5f)));
      ofs << ' ' << r << ' ' << g << ' ' << b;
    }
    ofs << '\n';
  }
  return true;
}

bool SaveMeshPly(const std::string& path, const TriangleMesh& mesh) {
  // 场景：扫完导出三角网（post.out_mesh，如 out/recon.ply）
  fs::create_directories(fs::path(path).parent_path());
  std::ofstream ofs(path);
  if (!ofs) return false;
  const bool with_color = mesh.colors.size() == mesh.vertices.size() &&
                          !mesh.vertices.empty();
  ofs << "ply\nformat ascii 1.0\n";
  ofs << "element vertex " << mesh.vertices.size() << "\n";
  ofs << "property float x\nproperty float y\nproperty float z\n";
  if (!mesh.normals.empty()) {
    ofs << "property float nx\nproperty float ny\nproperty float nz\n";
  }
  if (with_color) {
    ofs << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
  }
  ofs << "element face " << mesh.triangles.size() << "\n";
  ofs << "property list uchar int vertex_indices\n";
  ofs << "end_header\n";
  ofs.setf(std::ios::fixed);
  ofs.precision(6);
  for (size_t i = 0; i < mesh.vertices.size(); ++i) {
    const auto& v = mesh.vertices[i];
    ofs << v.x() << ' ' << v.y() << ' ' << v.z();
    if (!mesh.normals.empty()) {
      const auto& n = mesh.normals[i];
      ofs << ' ' << n.x() << ' ' << n.y() << ' ' << n.z();
    }
    if (with_color) {
      const auto& c = mesh.colors[i];
      const int r = std::max(0, std::min(255, static_cast<int>(c.x() * 255.f + 0.5f)));
      const int g = std::max(0, std::min(255, static_cast<int>(c.y() * 255.f + 0.5f)));
      const int b = std::max(0, std::min(255, static_cast<int>(c.z() * 255.f + 0.5f)));
      ofs << ' ' << r << ' ' << g << ' ' << b;
    }
    ofs << '\n';
  }
  for (const auto& t : mesh.triangles) {
    ofs << "3 " << t.x() << ' ' << t.y() << ' ' << t.z() << '\n';
  }
  return true;
}

}  // namespace tsdf_recon
