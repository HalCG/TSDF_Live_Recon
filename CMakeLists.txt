cmake_minimum_required(VERSION 3.20)
project(TSDF_Live_Recon LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(TSDF_THIRD_PARTY "${CMAKE_SOURCE_DIR}/third_party")
set(EIGEN3_INCLUDE_DIR "${TSDF_THIRD_PARTY}/eigen-3.4.0" CACHE PATH "Eigen root")
set(STB_INCLUDE_DIR "${TSDF_THIRD_PARTY}/stb" CACHE PATH "stb root")
set(FACE3D_ROOT "C:/Users/lee/Music/Face3DReconEngine" CACHE PATH "Face3DReconEngine root")

# GLFW
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${TSDF_THIRD_PARTY}/glfw-3.4" "${CMAKE_BINARY_DIR}/glfw-build")

# Face3D meshing stack (VoxelFusion + Screened Poisson + hole repair), no texture.
set(TSDF_HAS_FACE3D OFF)
if(EXISTS "${FACE3D_ROOT}/3rdparty/meshrecon/CMakeLists.txt" AND
   EXISTS "${FACE3D_ROOT}/src/meshing/poisson_recon.cpp")
  message(STATUS "Using Face3DReconEngine meshing from ${FACE3D_ROOT}")
  add_subdirectory("${FACE3D_ROOT}/3rdparty/meshrecon" "${CMAKE_BINARY_DIR}/meshrecon-build")

  add_library(face3d_meshing STATIC
    "${FACE3D_ROOT}/src/common/logger.cpp"
    "${FACE3D_ROOT}/src/meshing/voxel_fusion.cpp"
    "${FACE3D_ROOT}/src/meshing/halfedge_mesh.cpp"
    "${FACE3D_ROOT}/src/meshing/mesh_hole_repair.cpp"
    "${FACE3D_ROOT}/src/meshing/poisson_recon.cpp"
  )
  target_include_directories(face3d_meshing PUBLIC
    "${FACE3D_ROOT}/include"
    "${EIGEN3_INCLUDE_DIR}"
  )
  target_link_libraries(face3d_meshing PUBLIC meshrecon)
  target_compile_definitions(face3d_meshing PUBLIC HAVE_MESHRECON_POISSON)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(face3d_meshing PUBLIC OpenMP::OpenMP_CXX)
  endif()
  set(TSDF_HAS_FACE3D ON)
else()
  message(WARNING "Face3DReconEngine not found at ${FACE3D_ROOT}; Poisson meshing disabled")
endif()

set(TSDF_SOURCES
  src/main.cpp
  src/config.cpp
  src/image_io.cpp
  src/dataset.cpp
  src/pose_provider.cpp
  src/tsdf_fusion.cpp
  src/marching_cubes.cpp
  src/mesh_postprocess.cpp
  src/slam_pose_provider.cpp
  src/viewer.cpp
  src/scan_app.cpp
)
if(TSDF_HAS_FACE3D)
  list(APPEND TSDF_SOURCES src/face3d_mesher.cpp)
endif()

add_executable(tsdf_scan_app ${TSDF_SOURCES})

target_include_directories(tsdf_scan_app PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${EIGEN3_INCLUDE_DIR}
  ${STB_INCLUDE_DIR}
)

target_link_libraries(tsdf_scan_app PRIVATE glfw)
if(TSDF_HAS_FACE3D)
  target_link_libraries(tsdf_scan_app PRIVATE face3d_meshing)
  target_compile_definitions(tsdf_scan_app PRIVATE TSDF_HAS_FACE3D=1)
endif()

# OpenMP：TSDF Integrate 并行（否则单核跑满、拖拽时 UI 假死）。
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(tsdf_scan_app PRIVATE OpenMP::OpenMP_CXX)
  message(STATUS "tsdf_scan_app: OpenMP enabled")
else()
  message(WARNING "OpenMP not found; TSDF stay single-threaded")
endif()

if(WIN32)
  target_link_libraries(tsdf_scan_app PRIVATE opengl32 gdi32)
endif()

if(MSVC)
  target_compile_options(tsdf_scan_app PRIVATE /W4 /utf-8)
else()
  target_compile_options(tsdf_scan_app PRIVATE -Wall -Wextra -O2)
endif()

add_custom_command(TARGET tsdf_scan_app POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:tsdf_scan_app>/configs
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          ${CMAKE_SOURCE_DIR}/configs/live_scan.json
          $<TARGET_FILE_DIR:tsdf_scan_app>/configs/live_scan.json
)
