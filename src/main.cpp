// =============================================================================
// 程序入口
//
// 用法：
//   tsdf_scan_app [config.json]
// 默认配置：configs/live_scan.json
// =============================================================================

#include "tsdf_recon/config.hpp"
#include "tsdf_recon/scan_app.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  try {
    std::string config_path = "configs/live_scan.json";
    if (argc >= 2) {
      config_path = argv[1];
    }

    tsdf_recon::AppConfig cfg = tsdf_recon::LoadConfigFromJsonFile(config_path);
    std::cout << "Loaded config: " << config_path << "\n";

    tsdf_recon::ScanApp app(std::move(cfg));
    return app.Run();
  } catch (const std::exception& e) {
    std::cerr << "Fatal: " << e.what() << "\n";
    return 1;
  }
}
