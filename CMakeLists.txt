cmake_minimum_required(VERSION 3.19)
project(tiktoken_c LANGUAGES C)

include(GNUInstallDirs)
include(cmake/configure-package.cmake)

find_program(CARGO_EXECUTABLE cargo REQUIRED NO_CMAKE_FIND_ROOT_PATH)
execute_process(
  COMMAND "${CARGO_EXECUTABLE}" metadata --format-version 1 --no-deps
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  OUTPUT_VARIABLE cargo_metadata
  COMMAND_ERROR_IS_FATAL ANY
)
string(JSON package_version GET "${cargo_metadata}" packages 0 version)

set(TIKTOKEN_C_CARGO_TARGET "$ENV{CARGO_BUILD_TARGET}" CACHE STRING
  "Cargo target triple when building for a non-default target")
set(cargo_target_args)
set(cargo_release_dir release)
if(TIKTOKEN_C_CARGO_TARGET)
  list(APPEND cargo_target_args --target "${TIKTOKEN_C_CARGO_TARGET}")
  set(cargo_release_dir "${TIKTOKEN_C_CARGO_TARGET}/release")
endif()

set(default_dir "${CMAKE_CURRENT_BINARY_DIR}/default")
set(logging_dir "${CMAKE_CURRENT_BINARY_DIR}/logging")
add_custom_target(tiktoken_c_build ALL
  COMMAND "${CARGO_EXECUTABLE}" build --release
    --target-dir "${default_dir}" ${cargo_target_args}
  COMMAND "${CARGO_EXECUTABLE}" build --release --features logging
    --target-dir "${logging_dir}" ${cargo_target_args}
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  USES_TERMINAL
  VERBATIM
)

function(install_tiktoken_c_libraries target_dir suffix)
  set(artifacts "${target_dir}/${cargo_release_dir}")
  if(WIN32)
    install(FILES "${artifacts}/tiktoken_c.dll"
      DESTINATION "${CMAKE_INSTALL_BINDIR}${suffix}")
    install(FILES "${artifacts}/tiktoken_c.dll.lib" "${artifacts}/tiktoken_c.lib"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}${suffix}")
  else()
    install(FILES "${artifacts}/libtiktoken_c${CMAKE_SHARED_LIBRARY_SUFFIX}"
                  "${artifacts}/libtiktoken_c.a"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}${suffix}")
  endif()
endfunction()

install_tiktoken_c_libraries("${default_dir}" "")
install_tiktoken_c_libraries("${logging_dir}" "/logging")
install(FILES tiktoken.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES LICENSE.txt DESTINATION "${CMAKE_INSTALL_DOCDIR}")

set(package_metadata "${CMAKE_CURRENT_BINARY_DIR}/package_metadata")
set(cmake_destination "${CMAKE_INSTALL_LIBDIR}/cmake/tiktoken-c")
set(pkgconfig_destination "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
if(APPLE)
  set(static_libs "-liconv -lpthread -lm -lc")
else()
  set(static_libs "-lgcc_s -lutil -lrt -lpthread -lm -ldl -lc")
endif()
tiktoken_c_configure_package(
  "${package_metadata}" "${package_version}" "${cmake_destination}"
  "${pkgconfig_destination}" "${CMAKE_INSTALL_INCLUDEDIR}"
  "${CMAKE_INSTALL_LIBDIR}" "${CMAKE_INSTALL_BINDIR}" "${static_libs}"
)
install(FILES "${package_metadata}/tiktoken-c-config.cmake"
              "${package_metadata}/tiktoken-c-config-version.cmake"
  DESTINATION "${cmake_destination}")
if(UNIX)
  install(FILES "${package_metadata}/tiktoken-c.pc"
                "${package_metadata}/tiktoken-c-static.pc"
                "${package_metadata}/tiktoken-c-logging.pc"
                "${package_metadata}/tiktoken-c-logging-static.pc"
    DESTINATION "${pkgconfig_destination}")
endif()
