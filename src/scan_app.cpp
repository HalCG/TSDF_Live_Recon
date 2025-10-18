// =============================================================================
// ScanApp：单一「边扫边建图」路径（方案 A）
//
//   [A] 主线程：开窗 + 加载 dataset_dir
//   [B] Worker：按 playback_fps 喂深度 → 位姿(真值/估) → TSDF → 终稿构网
//   [C] 主线程：消费快照/日志；关窗置 cancel
//
// 切勿在 worker 里调 GLFW；切勿在主线程写 TsdfFusion。
// =============================================================================

#include "tsdf_recon/scan_app.hpp"

#include "tsdf_recon/dataset.hpp"
#include "tsdf_recon/mesh_postprocess.hpp"
#include "tsdf_recon/pose_provider.hpp"
#include "tsdf_recon/slam_pose_provider.hpp"
#include "tsdf_recon/tsdf_fusion.hpp"
#include "tsdf_recon/viewer.hpp"

#if defined(TSDF_HAS_FACE3D)
#include "tsdf_recon/face3d_mesher.hpp"
#endif

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace tsdf_recon {
namespace {

struct UiSnapshot {
  PointCloud fused;
  PointCloud live;
  TriangleMesh mesh;
  Eigen::Matrix4d c2w = Eigen::Matrix4d::Identity();
  std::string status;
  bool has_camera = false;
  bool has_fused = false;
  bool has_live = false;
  bool has_mesh = false;
  int frame_i = 0;
  int frame_n = 0;
};

enum class WorkerPhase { Running, Done, Aborted };

struct SharedState {
  std::mutex mu;
  UiSnapshot snap;
  bool dirty = false;
  WorkerPhase phase = WorkerPhase::Running;
  int exit_code = 0;
  std::string log_line;
  bool has_log = false;
};

void Publish(SharedState& shared, UiSnapshot&& s) {
  std::lock_guard<std::mutex> lock(shared.mu);
  shared.snap = std::move(s);
  shared.dirty = true;
}

void PublishLog(SharedState& shared, std::string line) {
  std::lock_guard<std::mutex> lock(shared.mu);
  shared.log_line = std::move(line);
  shared.has_log = true;
}

}  // namespace

ScanApp::ScanApp(AppConfig cfg) : cfg_(std::move(cfg)) {}

int ScanApp::Run() {
  PrintConfigSummary(cfg_);
  std::cout.flush();

  // ========== [A.1] 开窗 ==========
  Viewer viewer(cfg_.window_width, cfg_.window_height, cfg_.window_title);
  viewer.SetViewMode(cfg_.view_mode == "follow" ? ViewMode::FollowCamera
                                                : ViewMode::FreeOrbit);
  viewer.SetStatus("starting...");
  viewer.Poll();
  viewer.Draw();

  // ========== [A.2] 磁盘 RGB-D（必填 dataset_dir）==========
  if (cfg_.dataset_dir.empty()) {
    std::cerr << "dataset_dir required\n";
    return 1;
  }
  Dataset dataset(cfg_.dataset_dir);
  Intrinsics intrinsics = dataset.Meta().intrinsics;
  cfg_.fusion.depth_scale = dataset.Meta().depth_scale;
  cfg_.fusion.depth_trunc = dataset.Meta().depth_trunc;
  const size_t num_frames = dataset.NumFrames();
  const bool use_slam = (cfg_.pose_source == "slam");
  std::vector<Eigen::Matrix4d> known_poses = dataset.Meta().poses;
  if (!use_slam && known_poses.size() < num_frames) {
    std::cerr << "pose_source=dataset 需要 poses.txt 覆盖全部深度帧\n";
    return 1;
  }
  std::cout << "[Data] RGB-D from " << cfg_.dataset_dir
            << "  frames=" << num_frames
            << (use_slam ? "  poses=estimate (slam)\n"
                         : "  poses=dataset GT (poses.txt)\n");

  const int preview_n = std::max(1, cfg_.fusion.preview_every_n);
  const int preview_mesh_n = cfg_.fusion.preview_mesh_every_n;  // 0=关闭边扫构网

  SharedState shared;
  std::atomic<bool> cancel{false};

  std::cout << "[Phase] Live scanning (" << num_frames
            << " frames) — TSDF on WORKER, UI on MAIN\n";
  std::cout << "[Hint] orange=fused surface   cyan=current depth"
            << "   green=virtual camera (FREE view)\n";
  std::cout << "[Hint] C=follow camera  F=free orbit  V/Tab=toggle\n";
  std::cout.flush();

  // =========================================================================
  // [B] Worker
  // =========================================================================
  std::thread worker([&]() {
    std::unique_ptr<IPoseProvider> pose_provider;
    std::unique_ptr<SlamPoseProvider> slam_tracker;
    if (!use_slam) {
      pose_provider = CreatePoseProvider(cfg_, intrinsics, known_poses);
      pose_provider->Reset();
      PublishLog(shared, std::string("[Pose] provider=") + pose_provider->Name());
    } else {
      slam_tracker = std::make_unique<SlamPoseProvider>(
          cfg_.slam, intrinsics, cfg_.fusion.depth_scale, cfg_.fusion.depth_trunc);
      slam_tracker->Reset();
      PublishLog(shared,
                 "[Pose] provider=frame_to_frame_gated (ICP + quality gate)  nn=" +
                     cfg_.slam.nn_backend);
    }

    TsdfFusion fusion(cfg_.fusion, intrinsics);

    std::vector<Eigen::Matrix4d> used_poses;
    used_poses.reserve(num_frames);

    std::vector<FramePacket> kept_frames;
    if (use_slam) kept_frames.reserve(num_frames);

    using clock = std::chrono::steady_clock;
    const auto wall_t0 = clock::now();
    const bool pace_fps = (cfg_.playback_fps > 0.0);
    const auto frame_period =
        pace_fps ? std::chrono::duration_cast<clock::duration>(
                       std::chrono::duration<double>(1.0 / cfg_.playback_fps))
                 : clock::duration::zero();
    auto next_frame_due = clock::now();

    for (size_t i = 0; i < num_frames; ++i) {
      if (pace_fps) {
        std::this_thread::sleep_until(next_frame_due);
        next_frame_due += frame_period;
      }

      if (cancel.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lock(shared.mu);
        shared.phase = WorkerPhase::Aborted;
        shared.exit_code = 2;
        return;
      }

      FramePacket frame = dataset.LoadFrame(i);
      Eigen::Matrix4d c2w = Eigen::Matrix4d::Identity();
      bool integrate = true;

      if (use_slam) {
        // 帧间：相对上一合格关键帧；初值=上次合格 Δ；门控不过则不融、不进关键帧
        const PoseTrackResult track = slam_tracker->Track(frame);
        c2w = track.c2w;
        integrate = track.accepted;
        if (!track.accepted) {
          PublishLog(shared, "[Track] REJECT frame " + std::to_string(i + 1) +
                                 "  reason=" + track.reason +
                                 "  skip=" + std::to_string(track.skipped_before) +
                                 "  corr=" + std::to_string(track.correspondences) +
                                 "  inlier=" + std::to_string(track.inlier_ratio) +
                                 "  rmse=" + std::to_string(track.rmse));
        } else if (i > 0 && (i <= 30 || track.skipped_before > 0 ||
                             track.reason == "ok_recover")) {
          std::string line = "[Track] ACCEPT frame " + std::to_string(i + 1) +
                             "  corr=" + std::to_string(track.correspondences) +
                             "  inlier=" + std::to_string(track.inlier_ratio) +
                             "  rmse_mm=" + std::to_string(track.rmse * 1000.f) +
                             "  dR=" + std::to_string(track.step_rot_deg) +
                             "deg  dt_mm=" + std::to_string(track.step_trans * 1000.0);
          if (i < known_poses.size()) {
            const double err_mm =
                (c2w.block<3, 1>(0, 3) - known_poses[i].block<3, 1>(0, 3)).norm() *
                1000.0;
            line += "  |t-gt|_mm=" + std::to_string(err_mm);
          }
          PublishLog(shared, std::move(line));
        }
      } else {
        c2w = pose_provider->NextPose(frame);
      }

      // 青点始终用本帧深度（在 move 之前）
      auto live_cloud =
          BackProjectDepth(frame, c2w, intrinsics, cfg_.fusion.depth_scale,
                           std::max(1, cfg_.fusion.preview_depth_stride),
                           cfg_.fusion.depth_trunc);

      if (integrate) {
        used_poses.push_back(c2w);
        fusion.Integrate(frame, c2w);
        if (use_slam) {
          frame.camera_to_world = c2w;
          kept_frames.push_back(std::move(frame));
        }
      }

      UiSnapshot snap;
      snap.c2w = c2w;
      snap.has_camera = true;
      snap.live = std::move(live_cloud);
      snap.has_live = true;
      snap.frame_i = static_cast<int>(i + 1);
      snap.frame_n = static_cast<int>(num_frames);

      const int integrated = fusion.IntegratedFrames();
      const bool last = (i + 1 == num_frames);
      const bool do_fused =
          integrate && ((integrated % preview_n == 0) || last);
      if (do_fused) {
        snap.fused = fusion.ExtractPointCloud(
            /*iso=*/0.f, std::max(1, cfg_.fusion.preview_fused_stride));
        snap.has_fused = true;
      }

      const bool do_mesh = integrate && preview_mesh_n > 0 &&
                           ((integrated % preview_mesh_n == 0) || last);
      if (do_mesh) {
        snap.mesh = fusion.ExtractTriangleMesh(/*cell_stride=*/2);
        snap.has_mesh = true;
      }

      snap.status = "frame " + std::to_string(i + 1) + "/" +
                    std::to_string(num_frames) +
                    (integrate ? "  OK" : "  SKIP") +
                    "  fused_frames=" + std::to_string(integrated);
      if (use_slam) {
        snap.status += "  acc=" + std::to_string(slam_tracker->AcceptedCount()) +
                       "  rej=" + std::to_string(slam_tracker->RejectedCount());
      }
      if (do_fused) {
        PublishLog(shared, "[Scan] " + snap.status +
                               "  pts=" + std::to_string(snap.fused.points.size()));
      }
      Publish(shared, std::move(snap));

      if (!pace_fps && cfg_.scan_frame_delay_sec > 0.0) {
        std::this_thread::sleep_for(
            std::chrono::duration<double>(cfg_.scan_frame_delay_sec));
      }
    }

    if (use_slam && slam_tracker) {
      PublishLog(shared, "[Pose] done  accepted=" +
                             std::to_string(slam_tracker->AcceptedCount()) +
                             "  rejected=" +
                             std::to_string(slam_tracker->RejectedCount()));
    }

    if (cancel.load(std::memory_order_relaxed)) {
      std::lock_guard<std::mutex> lock(shared.mu);
      shared.phase = WorkerPhase::Aborted;
      shared.exit_code = 2;
      return;
    }

    // ---------- [B.2] 可选全局精炼 + 重融（占位 BA；仅 Fixed/旧 Slam provider）----------
    if (pose_provider && pose_provider->SupportsGlobalRefine() && !kept_frames.empty()) {
      PublishLog(shared, "[Phase] Global pose refine");
      {
        UiSnapshot s;
        s.status = "pose refine...";
        Publish(shared, std::move(s));
      }
      used_poses = pose_provider->GlobalRefine(kept_frames, used_poses);

      if (cfg_.slam.reintegrate_tsdf) {
        PublishLog(shared, "[Phase] Re-integrate");
        fusion.Reset();
        for (size_t i = 0; i < kept_frames.size(); ++i) {
          if (cancel.load(std::memory_order_relaxed)) break;
          fusion.Integrate(kept_frames[i], used_poses[i]);
          if (i % 3 == 0) {
            UiSnapshot s;
            s.c2w = used_poses[i];
            s.has_camera = true;
            s.fused = fusion.ExtractPointCloud(
                0.f, std::max(1, cfg_.fusion.preview_fused_stride));
            s.has_fused = true;
            s.status = "reintegrate " + std::to_string(i + 1);
            Publish(shared, std::move(s));
          }
        }
      }
    }

    if (cancel.load(std::memory_order_relaxed)) {
      std::lock_guard<std::mutex> lock(shared.mu);
      shared.phase = WorkerPhase::Aborted;
      shared.exit_code = 2;
      return;
    }

    // ---------- [B.3] 可选：导出点云预览 ----------
    PointCloud final_fused =
        fusion.ExtractPointCloud(0.f, std::max(1, cfg_.fusion.preview_fused_stride));
    if (cfg_.post.export_preview && !cfg_.post.out_preview_cloud.empty()) {
      ExportPointCloud(final_fused, cfg_.post.out_preview_cloud);
      PublishLog(shared, "[Export] preview cloud -> " + cfg_.post.out_preview_cloud);
    }

    // ---------- [B.4] 终稿构网（默认只上屏，不强制写盘）----------
    PublishLog(shared, "[Phase] Final mesh extract + postprocess (no color)");
    {
      UiSnapshot s;
      s.status = "meshing...";
      s.fused = final_fused;
      s.has_fused = true;
      if (!used_poses.empty()) {
        s.c2w = used_poses.back();
        s.has_camera = true;
      }
      Publish(shared, std::move(s));
    }

    TriangleMesh mesh;
    bool meshed = false;
#if defined(TSDF_HAS_FACE3D)
    if (cfg_.post.mesh_backend == "poisson") {
      auto oriented = fusion.ExtractOrientedPointCloud();
      PublishLog(shared, "[Mesh] Face3D Poisson on " +
                             std::to_string(oriented.points.size()) +
                             " oriented points");
      Face3dMeshOptions opt;
      opt.voxel_size_mm = cfg_.post.poisson_voxel_mm;
      opt.poisson_depth = cfg_.post.poisson_depth;
      opt.trim_threshold = cfg_.post.poisson_trim;
      opt.poisson_scale = cfg_.post.poisson_scale;
      opt.repair_holes = cfg_.post.poisson_repair_holes;
      meshed = MeshWithFace3d(oriented, mesh, opt);
      if (!meshed) {
        PublishLog(shared, "[Mesh] Face3D failed, falling back to marching_cubes");
      }
    }
#endif
    if (!meshed) {
      auto raw = fusion.ExtractTriangleMesh(/*cell_stride=*/1);
      mesh = PostProcessMesh(raw, cfg_.post);
    } else {
      mesh = PostProcessMesh(mesh, cfg_.post);
    }

    if (cfg_.post.export_mesh && !cfg_.post.out_mesh.empty()) {
      ExportMesh(mesh, cfg_.post.out_mesh);
      PublishLog(shared, "[Export] mesh -> " + cfg_.post.out_mesh);
    } else {
      PublishLog(shared, "[Done] mesh on screen only (export_mesh=false)");
    }
    PublishLog(shared, "[Done] verts=" + std::to_string(mesh.vertices.size()) +
                           "  tris=" + std::to_string(mesh.triangles.size()));

    const double wall_ms =
        std::chrono::duration<double, std::milli>(clock::now() - wall_t0).count();
    if (slam_tracker) {
      PublishLog(shared, "[Perf] wall_ms=" + std::to_string(wall_ms) + "  " +
                             slam_tracker->FormatPerfSummary());
      const std::string path = "out/perf_" + slam_tracker->PerfFileTag() + ".txt";
      std::ofstream ofs(path);
      if (ofs) {
        ofs << "wall_ms=" << wall_ms << "\n"
            << slam_tracker->FormatPerfSummary() << "\n"
            << "fused_frames=" << fusion.IntegratedFrames() << "\n"
            << "mesh_verts=" << mesh.vertices.size() << "\n"
            << "mesh_tris=" << mesh.triangles.size() << "\n"
            << "playback_fps=" << cfg_.playback_fps << "\n"
            << "dataset_dir=" << cfg_.dataset_dir << "\n";
        PublishLog(shared, "[Perf] wrote " + path);
      }
    }

    UiSnapshot done_snap;
    done_snap.fused = std::move(final_fused);
    done_snap.has_fused = true;
    done_snap.live = PointCloud{};
    done_snap.has_live = true;  // 清空青点，避免终稿被当前帧盖住
    done_snap.mesh = std::move(mesh);
    done_snap.has_mesh = true;
    if (!used_poses.empty()) {
      done_snap.c2w = used_poses.back();
      done_snap.has_camera = true;
    }
    done_snap.status = "done — mesh on screen (close window)";
    Publish(shared, std::move(done_snap));

    std::lock_guard<std::mutex> lock(shared.mu);
    shared.phase = WorkerPhase::Done;
    shared.exit_code = 0;
  });

  // =========================================================================
  // [C] 主线程 UI
  // =========================================================================
  WorkerPhase phase = WorkerPhase::Running;
  int exit_code = 0;
  while (viewer.Alive()) {
    viewer.Poll();

    {
      std::lock_guard<std::mutex> lock(shared.mu);
      if (shared.has_log) {
        std::cout << shared.log_line << std::endl;
        shared.has_log = false;
      }
      if (shared.dirty) {
        UiSnapshot& s = shared.snap;
        if (s.has_camera) viewer.SetLiveCamera(s.c2w);
        if (s.has_live) viewer.SetLiveFrameCloud(std::move(s.live));
        if (s.has_fused) viewer.SetPointCloud(std::move(s.fused));
        if (s.has_mesh) viewer.SetMesh(std::move(s.mesh));
        if (!s.status.empty()) viewer.SetStatus(s.status);
        shared.dirty = false;
      }
      phase = shared.phase;
      exit_code = shared.exit_code;
    }

    viewer.Draw();

    if (phase == WorkerPhase::Done || phase == WorkerPhase::Aborted) break;

    std::this_thread::sleep_for(std::chrono::milliseconds(8));
  }

  if (phase == WorkerPhase::Running) {
    cancel.store(true, std::memory_order_relaxed);
    std::cerr << "[Scan] window closed, cancelling worker...\n";
  }

  if (worker.joinable()) worker.join();

  {
    std::lock_guard<std::mutex> lock(shared.mu);
    phase = shared.phase;
    exit_code = shared.exit_code;
  }

  if (phase == WorkerPhase::Aborted || exit_code == 2) {
    return 2;
  }

  if (const char* auto_exit = std::getenv("TSDF_AUTO_EXIT");
      auto_exit != nullptr && auto_exit[0] == '1') {
    return 0;
  }

  if (!viewer.Alive()) return 0;

  std::cout << "[Done] Close window to exit.\n";
  viewer.RunUntilClosed();
  return 0;
}

}  // namespace tsdf_recon
