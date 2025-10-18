#pragma once

#include "tsdf_recon/config.hpp"

namespace tsdf_recon {

// ---------------------------------------------------------------------------
// 扫描应用入口：编排「取帧 → 位姿 → TSDF 融合 → 预览 → 构网导出」
//
// 线程模型（重要）：
//   - 主线程：仅 GLFW 事件 + 绘制；通过 UiSnapshot 消费 worker 结果
//   - Worker：GenerateFrame / Integrate / 抽点 / 可选 BA 重融 / 构网
//   - 共享：mutex 保护的快照；atomic cancel 供关窗中止
//
// 显示约定：橙 = 融合 TSDF 表面预览；青 = 当前帧深度反投影。
// 实现见 src/scan_app.cpp；构网选型见 docs/architecture-meshing.md。
// ---------------------------------------------------------------------------
class ScanApp {
 public:
  explicit ScanApp(AppConfig cfg);
  // 阻塞至扫描结束并（通常）关闭窗口；返回进程退出码（0 正常，2 取消等）。
  int Run();

 private:
  AppConfig cfg_;
};

}  // namespace tsdf_recon
