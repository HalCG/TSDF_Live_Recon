# third_party（TSDF_Live_Recon）

## 当前运行时依赖（CMake 会用到）

| 目录 | 用途 |
|------|------|
| `eigen-3.4.0/` | 线性代数 |
| `glfw-3.4/` | 窗口 / OpenGL |
| `stb/` | 图像读写 |

## 仅作参考（不参与本工程链接）

| 目录 | 说明 |
|------|------|
| `Open3D/` | 上游 **Open3D 0.18.0** 源码，对照阅读用。工程名已与 Open3D 脱钩；默认构建**不**链接（MinGW 下官方未支持）。 |

历史尝试留下的重复解压、zip、MinGW 半成品构建目录已清理；需要时可从  
https://github.com/isl-org/Open3D/releases/tag/v0.18.0 再下。
