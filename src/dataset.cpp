// =============================================================================
// RGB-D 数据集加载：读 meta / 位姿 / 按帧加载 color+depth
// =============================================================================

#include "tsdf_recon/dataset.hpp"

#include "tsdf_recon/image_io.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace tsdf_recon {
namespace {

std::string JoinPath(const std::string& a, const std::string& b) {
  if (a.empty()) return b;
  if (a.back() == '/' || a.back() == '\\') return a + b;
  return a + "/" + b;
}

std::string ReadText(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Cannot read: " + path);
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

double LookupNumber(const std::string& text, const std::string& key, double fallback) {
  std::regex re("\"" + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)");
  std::smatch m;
  if (std::regex_search(text, m, re)) return std::stod(m[1]);
  return fallback;
}

int LookupInt(const std::string& text, const std::string& key, int fallback) {
  return static_cast<int>(LookupNumber(text, key, fallback));
}

std::string LookupString(const std::string& text, const std::string& key,
                         const std::string& fallback) {
  std::regex re("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
  std::smatch m;
  if (std::regex_search(text, m, re)) return m[1];
  return fallback;
}

std::vector<std::string> ListNumberedImages(const std::string& dir,
                                            const std::vector<std::string>& exts) {
  std::vector<std::string> out;
  for (int i = 0; i < 100000; ++i) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%05d", i);
    bool found = false;
    for (const auto& ext : exts) {
      const std::string path = JoinPath(dir, std::string(buf) + ext);
      std::ifstream probe(path, std::ios::binary);
      if (probe.good()) {
        out.push_back(path);
        found = true;
        break;
      }
    }
    if (!found) break;
  }
  return out;
}

}  // namespace

std::vector<Eigen::Matrix4d> LoadPosesFile(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Cannot open poses: " + path);
  std::vector<Eigen::Matrix4d> poses;
  std::string line;
  std::vector<double> nums;
  auto flush_pose = [&]() {
    if (nums.size() < 16) return;
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    for (int i = 0; i < 16; ++i) T(i / 4, i % 4) = nums[static_cast<size_t>(i)];
    poses.push_back(T);
    nums.erase(nums.begin(), nums.begin() + 16);
  };
  while (std::getline(ifs, line)) {
    const auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream ss(line);
    double v = 0.0;
    while (ss >> v) {
      nums.push_back(v);
      if (nums.size() >= 16) flush_pose();
    }
  }
  if (poses.empty()) throw std::runtime_error("No poses loaded from: " + path);
  return poses;
}

void SavePosesFile(const std::string& path, const std::vector<Eigen::Matrix4d>& poses) {
  std::ofstream ofs(path);
  if (!ofs) throw std::runtime_error("Cannot write poses: " + path);
  ofs.setf(std::ios::fixed);
  ofs.precision(8);
  for (const auto& T : poses) {
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) ofs << T(r, c) << (c == 3 ? '\n' : ' ');
    }
  }
}

Dataset::Dataset(const std::string& root_dir) : root_(root_dir) {
  const std::string intr_path = JoinPath(root_, "intrinsics.json");
  const std::string meta_path = JoinPath(root_, "meta.json");
  if (std::ifstream(intr_path)) {
    const std::string text = ReadText(intr_path);
    meta_.intrinsics.width = LookupInt(text, "width", 640);
    meta_.intrinsics.height = LookupInt(text, "height", 480);
    meta_.intrinsics.fx = LookupNumber(text, "fx", 525.0);
    meta_.intrinsics.fy = LookupNumber(text, "fy", 525.0);
    meta_.intrinsics.cx = LookupNumber(text, "cx", 319.5);
    meta_.intrinsics.cy = LookupNumber(text, "cy", 239.5);
  }
  if (std::ifstream(meta_path)) {
    const std::string text = ReadText(meta_path);
    meta_.depth_scale = LookupNumber(text, "depth_scale", meta_.depth_scale);
    meta_.depth_trunc = LookupNumber(text, "depth_trunc", meta_.depth_trunc);
    meta_.pose_convention =
        LookupString(text, "pose_convention", meta_.pose_convention);
  }
  meta_.color_paths =
      ListNumberedImages(JoinPath(root_, "color"), {".jpg", ".png", ".jpeg"});
  meta_.depth_paths = ListNumberedImages(JoinPath(root_, "depth"), {".png"});
  if (meta_.depth_paths.empty()) {
    throw std::runtime_error("dataset empty depth/: " + root_);
  }
  // poses.txt 可选：边扫 SLAM 不依赖；有则加载供对照，无则填单位阵占位
  const std::string poses_path = JoinPath(root_, "poses.txt");
  if (std::ifstream(poses_path)) {
    meta_.poses = LoadPosesFile(poses_path);
    if (meta_.pose_convention == "world_to_camera") {
      for (auto& T : meta_.poses) T = T.inverse().eval();
    }
  } else {
    meta_.poses.assign(meta_.depth_paths.size(), Eigen::Matrix4d::Identity());
    std::cout << "[Dataset] no poses.txt — identity placeholders (SLAM will estimate)\n";
  }
  if (meta_.poses.size() < meta_.depth_paths.size()) {
    while (meta_.poses.size() < meta_.depth_paths.size()) {
      meta_.poses.push_back(Eigen::Matrix4d::Identity());
    }
  }
  if (!meta_.color_paths.empty() &&
      meta_.color_paths.size() != meta_.depth_paths.size()) {
    throw std::runtime_error("dataset color/depth count mismatch: " + root_);
  }
  std::cout << "[Dataset] " << meta_.depth_paths.size() << " frames from " << root_
            << "  color=" << meta_.color_paths.size() << "\n";
}

FramePacket Dataset::LoadFrame(size_t index) const {
  FramePacket packet;
  packet.index = static_cast<int>(index);
  if (index < meta_.color_paths.size()) {
    if (!LoadColorImage(meta_.color_paths[index], packet.color)) {
      throw std::runtime_error("failed color: " + meta_.color_paths[index]);
    }
  }
  if (!LoadDepthImage16(meta_.depth_paths[index], packet.depth)) {
    throw std::runtime_error("failed depth: " + meta_.depth_paths[index]);
  }
  packet.camera_to_world =
      (index < meta_.poses.size()) ? meta_.poses[index] : Eigen::Matrix4d::Identity();
  return packet;
}

}  // namespace tsdf_recon
