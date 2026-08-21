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
  bool append_camera_trail = true;  // false：只更新视锥，不往黄线轨迹追加
  bool clear_camera_trail = false;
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
  // publish_seq：每次 Publish/PublishStatus 递增；drawn_seq：主线程 Draw+Swap 之后提交。
  // dirty 清空只表示上传到 Viewer，不等于已经画上屏——等 drawn 才能进 BA。
  uint64_t publish_seq = 0;
  uint64_t drawn_seq = 0;
  WorkerPhase phase = WorkerPhase::Running;
  int exit_code = 0;
  std::string log_line;
  bool has_log = false;
};

// 单槽快照：若 UI 尚未取走上一帧，新包缺的几何字段从旧包并入，避免状态心跳盖掉 fused/live。
uint64_t Publish(SharedState& shared, UiSnapshot&& s) {
  std::lock_guard<std::mutex> lock(shared.mu);
  if (shared.dirty) {
    if (!s.has_fused && shared.snap.has_fused) {
      s.fused = std::move(shared.snap.fused);
      s.has_fused = true;
    }
    if (!s.has_live && shared.snap.has_live) {
      s.live = std::move(shared.snap.live);
      s.has_live = true;
    }
    if (!s.has_mesh && shared.snap.has_mesh) {
      s.mesh = std::move(shared.snap.mesh);
      s.has_mesh = true;
    }
  }
  shared.snap = std::move(s);
  shared.dirty = true;
  ++shared.publish_seq;
  return shared.publish_seq;
}

// 只改状态/相机，保留槽内几何（含已 move 走但仍可能残留的 has_* —— 见主线程消费时清 flag）。
uint64_t PublishStatus(SharedState& shared, std::string status,
                       const Eigen::Matrix4d* c2w = nullptr) {
  std::lock_guard<std::mutex> lock(shared.mu);
  shared.snap.status = std::move(status);
  if (c2w != nullptr) {
    shared.snap.c2w = *c2w;
    shared.snap.has_camera = true;
  }
  shared.dirty = true;
  ++shared.publish_seq;
  return shared.publish_seq;
}

void PublishLog(SharedState& shared, std::string line) {
  std::lock_guard<std::mutex> lock(shared.mu);
  shared.log_line = std::move(line);
  shared.has_log = true;
}

// 等主线程完成一次 Draw（drawn_seq >= seq）。比等 dirty 更严：避免「已上传未上屏」时 worker 冲进 BA 饿死 UI。
double WaitUntilDrawn(SharedState& shared, uint64_t seq, double timeout_ms) {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  for (;;) {
    {
      std::lock_guard<std::mutex> lock(shared.mu);
      if (shared.drawn_seq >= seq) {
        return std::chrono::duration<double, std::milli>(clock::now() - t0)
            .count();
      }
    }
    const double elapsed =
        std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    if (elapsed >= timeout_ms) return elapsed;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

// 硬等上屏：超时重试直到 drawn 或 cancel（扫完→BA 门槛）。
bool WaitUntilDrawnHard(SharedState& shared, uint64_t seq,
                        const std::atomic<bool>& cancel, int max_rounds = 120) {
  for (int round = 0; round < max_rounds; ++round) {
    if (cancel.load(std::memory_order_relaxed)) return false;
    WaitUntilDrawn(shared, seq, 500.0);
    std::lock_guard<std::mutex> lock(shared.mu);
    if (shared.drawn_seq >= seq) return true;
  }
  return false;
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
  std::cout << "[Hint] fused/frame: RGB if color present, else orange/cyan"
            << "   mesh=preview/final   green=cam (FREE)\n";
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
    auto ms_since = [](clock::time_point t0) {
      return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    };
    uint64_t last_scan_seq = 0;  // 末帧 Publish seq；BA 前须 drawn >= 它

    for (size_t i = 0; i < num_frames; ++i) {
      const auto frame_t0 = clock::now();
      double wait_ms = 0.0;
      if (pace_fps) {
        const auto before_wait = clock::now();
        std::this_thread::sleep_until(next_frame_due);
        wait_ms = ms_since(before_wait);
        next_frame_due += frame_period;
      }

      if (cancel.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lock(shared.mu);
        shared.phase = WorkerPhase::Aborted;
        shared.exit_code = 2;
        return;
      }

      const auto t_load0 = clock::now();
      FramePacket frame = dataset.LoadFrame(i);
      const double load_ms = ms_since(t_load0);
      Eigen::Matrix4d c2w = Eigen::Matrix4d::Identity();
      bool integrate = true;
      double track_ms = 0.0;

      if (use_slam) {
        // 帧间：相对上一合格关键帧；初值=上次合格 Δ；门控不过则不融、不进关键帧
        const auto t_tr0 = clock::now();
        const PoseTrackResult track = slam_tracker->Track(frame);
        track_ms = ms_since(t_tr0);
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
      const auto t_bp0 = clock::now();
      auto live_cloud =
          BackProjectDepth(frame, c2w, intrinsics, cfg_.fusion.depth_scale,
                           std::max(1, cfg_.fusion.preview_depth_stride),
                           cfg_.fusion.depth_trunc);
      const double backproj_ms = ms_since(t_bp0);

      double integrate_ms = 0.0;
      if (integrate) {
        used_poses.push_back(c2w);
        const auto t_in0 = clock::now();
        fusion.Integrate(frame, c2w);
        integrate_ms = ms_since(t_in0);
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
      const bool near_end = (i + 8 >= num_frames);
      // 末段每帧抽 fused，避免 preview_every_n 间隔 + 单槽覆盖导致橙点停在更早帧
      const bool do_fused =
          integrate && (near_end || (integrated % preview_n == 0) || last);
      double extract_fused_ms = 0.0;
      if (do_fused) {
        const auto t_ef0 = clock::now();
        snap.fused = fusion.ExtractPointCloud(
            /*iso=*/0.f, std::max(1, cfg_.fusion.preview_fused_stride));
        extract_fused_ms = ms_since(t_ef0);
        snap.has_fused = true;
      }

      const bool do_mesh = integrate && preview_mesh_n > 0 &&
                           ((integrated % preview_mesh_n == 0) || last);
      double extract_mesh_ms = 0.0;
      if (do_mesh) {
        const auto t_em0 = clock::now();
        snap.mesh = fusion.ExtractTriangleMesh(/*cell_stride=*/2);
        extract_mesh_ms = ms_since(t_em0);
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
        PublishLog(shared, "[Scan] " + snap.status + "  pts=" +
                               std::to_string(snap.fused.points.size()));
      }
      const uint64_t pub_seq = Publish(shared, std::move(snap));
      last_scan_seq = pub_seq;

      const double frame_total_ms = ms_since(frame_t0);
      // 末段等 Draw 再继续；末帧硬等，避免未上屏就进 BA
      if (last) {
        if (!WaitUntilDrawnHard(shared, pub_seq, cancel)) {
          std::lock_guard<std::mutex> lock(shared.mu);
          shared.phase = WorkerPhase::Aborted;
          shared.exit_code = 2;
          return;
        }
      } else if (near_end) {
        WaitUntilDrawn(shared, pub_seq, 400.0);
      }
      if (near_end || frame_total_ms > 40.0 || last) {
        std::ostringstream os;
        os << "[FrameTiming] frame=" << (i + 1) << "/" << num_frames
           << "  last=" << (last ? 1 : 0)
           << "  wait_ms=" << wait_ms
           << "  load_ms=" << load_ms
           << "  track_ms=" << track_ms
           << "  backproj_ms=" << backproj_ms
           << "  integrate_ms=" << integrate_ms
           << "  extract_fused_ms=" << extract_fused_ms
           << "  do_fused=" << (do_fused ? 1 : 0)
           << "  extract_mesh_ms=" << extract_mesh_ms
           << "  do_mesh=" << (do_mesh ? 1 : 0)
           << "  total_ms=" << frame_total_ms
           << "  since_start_ms=" << ms_since(wall_t0);
        std::cerr << os.str() << std::endl;
        PublishLog(shared, os.str());
      }

      if (!pace_fps && cfg_.scan_frame_delay_sec > 0.0) {
        std::this_thread::sleep_for(
            std::chrono::duration<double>(cfg_.scan_frame_delay_sec));
      }
    }

    {
      const std::string line = "[FrameTiming] scan_loop_done  since_start_ms=" +
                           std::to_string(ms_since(wall_t0)) +
                           "  kept=" + std::to_string(kept_frames.size()) +
                           "  poses=" + std::to_string(used_poses.size());
      std::cerr << line << std::endl;
      PublishLog(shared, line);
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

    // ---------- [B.2] 扫完全局精炼：相对 TSDF 批量校正位姿 + 可选重融 ----------
    // 对照产物：精炼前/后网格 + out/perf_global_ba.txt（global_ba.enabled 时）
    size_t mesh_before_verts = 0, mesh_before_tris = 0;
    size_t mesh_after_verts = 0, mesh_after_tris = 0;
    double ba_refine_ms = 0.0;
    double ba_reintegrate_ms = 0.0;
    double ba_mesh_before_ms = 0.0;
    double ba_mesh_after_ms = 0.0;
    TsdfFusion::PoseRefineStats ba_stats;
    const bool do_global_ba =
        use_slam && slam_tracker && slam_tracker->SupportsGlobalRefine() &&
        !kept_frames.empty() &&
        kept_frames.size() == used_poses.size();

    if (do_global_ba) {
      // 门槛：末帧已 Draw → 提示扫完 → 短停 → 再 BA（避免与末帧渲染抢 CPU）
      if (last_scan_seq == 0) {
        std::lock_guard<std::mutex> lock(shared.mu);
        last_scan_seq = shared.publish_seq;
      }
      if (!WaitUntilDrawnHard(shared, last_scan_seq, cancel)) {
        std::lock_guard<std::mutex> lock(shared.mu);
        shared.phase = WorkerPhase::Aborted;
        shared.exit_code = 2;
        return;
      }
      {
        const Eigen::Matrix4d* cam =
            used_poses.empty() ? nullptr : &used_poses.back();
        const uint64_t hold_seq = PublishStatus(
            shared, "scan complete — all frames rendered", cam);
        if (!WaitUntilDrawnHard(shared, hold_seq, cancel)) {
          std::lock_guard<std::mutex> lock(shared.mu);
          shared.phase = WorkerPhase::Aborted;
          shared.exit_code = 2;
          return;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      PublishLog(shared, "[Phase] Global pose refine (frame-to-model vs TSDF)  since_start_ms=" +
                             std::to_string(ms_since(wall_t0)));

      PublishStatus(shared, "BA mesh before...");
      {
        const auto t_mb0 = clock::now();
        TriangleMesh mesh_before =
            PostProcessMesh(fusion.ExtractTriangleMesh(/*cell_stride=*/1), cfg_.post);
        ba_mesh_before_ms =
            std::chrono::duration<double, std::milli>(clock::now() - t_mb0).count();
        mesh_before_verts = mesh_before.vertices.size();
        mesh_before_tris = mesh_before.triangles.size();
        if (!cfg_.slam.out_mesh_before_ba.empty()) {
          ExportMesh(mesh_before, cfg_.slam.out_mesh_before_ba);
          PublishLog(shared, "[BA] mesh before -> " + cfg_.slam.out_mesh_before_ba +
                                 "  verts=" + std::to_string(mesh_before_verts) +
                                 "  tris=" + std::to_string(mesh_before_tris));
        }
      }

      // BA 心跳只改标题，不改相机/点云
      PublishStatus(shared, "pose refine...");
      used_poses = fusion.RefinePosesAgainstModel(
          kept_frames, used_poses, cfg_.slam.max_corr_dist, &ba_stats,
          [&](size_t i, size_t n) {
            if (((i + 1) % 5) != 0 && (i + 1) != n) {
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
              return;
            }
            const uint64_t seq = PublishStatus(
                shared,
                "BA refine " + std::to_string(i + 1) + "/" + std::to_string(n));
            WaitUntilDrawn(shared, seq, 80.0);
            if (((i + 1) % 15) == 0 || (i + 1) == n) {
              PublishLog(shared, "[BA] refine " + std::to_string(i + 1) + "/" +
                                     std::to_string(n));
            }
          });
      ba_refine_ms = ba_stats.refine_ms;
      PublishLog(shared,
                 "[BA] refine frames=" + std::to_string(ba_stats.frames) +
                     "  updated=" + std::to_string(ba_stats.updated) +
                     "  mean_dt_mm=" +
                     std::to_string(ba_stats.mean_trans_delta * 1000.0) +
                     "  max_dt_mm=" +
                     std::to_string(ba_stats.max_trans_delta * 1000.0) +
                     "  mean_dR_deg=" +
                     std::to_string(ba_stats.mean_rot_delta_deg) +
                     "  refine_ms=" + std::to_string(ba_refine_ms));

      if (cfg_.slam.reintegrate_tsdf) {
        PublishLog(shared, "[Phase] Re-integrate after BA");
        const auto t_ri0 = clock::now();
        fusion.Reset();
        // 清空扫时黄线，重融只画精炼轨迹，避免平行叠线
        {
          UiSnapshot clear;
          clear.clear_camera_trail = true;
          clear.status = "reintegrate";
          if (!used_poses.empty()) {
            clear.c2w = used_poses.front();
            clear.has_camera = true;
            clear.append_camera_trail = false;
          }
          WaitUntilDrawn(shared, Publish(shared, std::move(clear)), 200.0);
        }
        for (size_t i = 0; i < kept_frames.size(); ++i) {
          if (cancel.load(std::memory_order_relaxed)) break;
          kept_frames[i].camera_to_world = used_poses[i];
          fusion.Integrate(kept_frames[i], used_poses[i]);
          if (i % 3 == 0) {
            UiSnapshot s;
            s.c2w = used_poses[i];
            s.has_camera = true;
            s.fused = fusion.ExtractPointCloud(
                0.f, std::max(1, cfg_.fusion.preview_fused_stride));
            s.has_fused = true;
            s.status = "reintegrate " + std::to_string(i + 1) + "/" +
                       std::to_string(kept_frames.size());
            WaitUntilDrawn(shared, Publish(shared, std::move(s)), 80.0);
          }
        }
        ba_reintegrate_ms =
            std::chrono::duration<double, std::milli>(clock::now() - t_ri0).count();
        PublishLog(shared, "[BA] reintegrate_ms=" + std::to_string(ba_reintegrate_ms));
      }

      PublishStatus(shared, "BA mesh after...");
      {
        const auto t_ma0 = clock::now();
        TriangleMesh mesh_after =
            PostProcessMesh(fusion.ExtractTriangleMesh(/*cell_stride=*/1), cfg_.post);
        ba_mesh_after_ms =
            std::chrono::duration<double, std::milli>(clock::now() - t_ma0).count();
        mesh_after_verts = mesh_after.vertices.size();
        mesh_after_tris = mesh_after.triangles.size();
        if (!cfg_.slam.out_mesh_after_ba.empty()) {
          ExportMesh(mesh_after, cfg_.slam.out_mesh_after_ba);
          PublishLog(shared, "[BA] mesh after -> " + cfg_.slam.out_mesh_after_ba +
                                 "  verts=" + std::to_string(mesh_after_verts) +
                                 "  tris=" + std::to_string(mesh_after_tris));
        }
      }
    } else if (pose_provider && pose_provider->SupportsGlobalRefine() &&
               !kept_frames.empty()) {
      // 非 slam provider 的旧入口（仍为 no-op GlobalRefine）
      used_poses = pose_provider->GlobalRefine(kept_frames, used_poses);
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
    PublishLog(shared, "[Phase] Final mesh extract + postprocess");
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
            << "dataset_dir=" << cfg_.dataset_dir << "\n"
            << "global_ba=" << (do_global_ba ? 1 : 0) << "\n";
        PublishLog(shared, "[Perf] wrote " + path);
      }
      if (do_global_ba && !cfg_.slam.out_perf_ba.empty()) {
        std::ofstream bofs(cfg_.slam.out_perf_ba);
        if (bofs) {
          bofs << "global_ba=1\n"
               << "trigger=" << cfg_.slam.global_ba_trigger << "\n"
               << "reintegrate=" << (cfg_.slam.reintegrate_tsdf ? 1 : 0) << "\n"
               << "frames=" << ba_stats.frames << "\n"
               << "updated=" << ba_stats.updated << "\n"
               << "mean_trans_delta_m=" << ba_stats.mean_trans_delta << "\n"
               << "max_trans_delta_m=" << ba_stats.max_trans_delta << "\n"
               << "mean_rot_delta_deg=" << ba_stats.mean_rot_delta_deg << "\n"
               << "max_rot_delta_deg=" << ba_stats.max_rot_delta_deg << "\n"
               << "refine_ms=" << ba_refine_ms << "\n"
               << "reintegrate_ms=" << ba_reintegrate_ms << "\n"
               << "mesh_before_ms=" << ba_mesh_before_ms << "\n"
               << "mesh_after_ms=" << ba_mesh_after_ms << "\n"
               << "mesh_before_verts=" << mesh_before_verts << "\n"
               << "mesh_before_tris=" << mesh_before_tris << "\n"
               << "mesh_after_verts=" << mesh_after_verts << "\n"
               << "mesh_after_tris=" << mesh_after_tris << "\n"
               << "mesh_before_path=" << cfg_.slam.out_mesh_before_ba << "\n"
               << "mesh_after_path=" << cfg_.slam.out_mesh_after_ba << "\n"
               << "wall_ms=" << wall_ms << "\n"
               << slam_tracker->FormatPerfSummary() << "\n"
               << "dataset_dir=" << cfg_.dataset_dir << "\n";
          PublishLog(shared, "[Perf] wrote " + cfg_.slam.out_perf_ba);
        }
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

    uint64_t applied_seq = 0;
    {
      std::lock_guard<std::mutex> lock(shared.mu);
      if (shared.has_log) {
        std::cout << shared.log_line << std::endl;
        shared.has_log = false;
      }
      if (shared.dirty) {
        UiSnapshot& s = shared.snap;
        if (s.clear_camera_trail) {
          viewer.ClearCameraTrail();
          s.clear_camera_trail = false;
        }
        if (s.has_camera) {
          viewer.SetLiveCamera(s.c2w, s.append_camera_trail);
        }
        // 取走后清 has_*，避免 PublishStatus 再次 dirty 时把已 move 空的几何重新上传
        if (s.has_live) {
          viewer.SetLiveFrameCloud(std::move(s.live));
          s.has_live = false;
        }
        if (s.has_fused) {
          viewer.SetPointCloud(std::move(s.fused));
          s.has_fused = false;
        }
        if (s.has_mesh) {
          viewer.SetMesh(std::move(s.mesh));
          s.has_mesh = false;
        }
        if (!s.status.empty()) viewer.SetStatus(s.status);
        shared.dirty = false;
        applied_seq = shared.publish_seq;
      }
      phase = shared.phase;
      exit_code = shared.exit_code;
    }

    viewer.Draw();

    // Draw/Swap 后再提交 drawn_seq，worker 的 WaitUntilDrawn 才能放行
    if (applied_seq != 0) {
      std::lock_guard<std::mutex> lock(shared.mu);
      if (applied_seq > shared.drawn_seq) shared.drawn_seq = applied_seq;
    }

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
