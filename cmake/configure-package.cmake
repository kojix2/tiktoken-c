include(CMakePackageConfigHelpers)

function(tiktoken_c_configure_package output_dir version cmake_dir pc_dir
    include_dir library_dir runtime_dir static_libs)
  set(TIKTOKEN_C_INCLUDE_DIR "${include_dir}")
  set(TIKTOKEN_C_LIBRARY_DIR "${library_dir}")
  set(TIKTOKEN_C_RUNTIME_DIR "${runtime_dir}")

  file(MAKE_DIRECTORY "${output_dir}")
  configure_package_config_file(
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tiktoken-c-config.cmake.in"
    "${output_dir}/tiktoken-c-config.cmake"
    INSTALL_DESTINATION "${cmake_dir}"
    PATH_VARS TIKTOKEN_C_INCLUDE_DIR TIKTOKEN_C_LIBRARY_DIR TIKTOKEN_C_RUNTIME_DIR
    NO_SET_AND_CHECK_MACRO
    NO_CHECK_REQUIRED_COMPONENTS_MACRO
  )
  write_basic_package_version_file(
    "${output_dir}/tiktoken-c-config-version.cmake"
    VERSION "${version}"
    COMPATIBILITY SameMinorVersion
  )

  set(TIKTOKEN_C_VERSION "${version}")
  set(TIKTOKEN_C_STATIC_LIBS "${static_libs}")
  if(IS_ABSOLUTE "${pc_dir}")
    set(TIKTOKEN_C_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
  else()
    get_filename_component(pc_full_dir "${pc_dir}" ABSOLUTE
      BASE_DIR "${CMAKE_INSTALL_PREFIX}")
    file(RELATIVE_PATH pc_to_prefix "${pc_full_dir}" "${CMAKE_INSTALL_PREFIX}")
    set(TIKTOKEN_C_PC_PREFIX "\${pcfiledir}")
    if(NOT pc_to_prefix STREQUAL "")
      string(APPEND TIKTOKEN_C_PC_PREFIX "/${pc_to_prefix}")
    endif()
  endif()

  foreach(dir LIBRARY INCLUDE)
    set(pc_path "${TIKTOKEN_C_${dir}_DIR}")
    if(pc_path STREQUAL ".")
      set(pc_path "\${prefix}")
    elseif(NOT IS_ABSOLUTE "${pc_path}")
      set(pc_path "\${prefix}/${pc_path}")
    endif()
    set("TIKTOKEN_C_PC_${dir}_DIR" "${pc_path}")
  endforeach()

  foreach(module tiktoken-c tiktoken-c-static tiktoken-c-logging tiktoken-c-logging-static)
    configure_file(
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${module}.pc.in"
      "${output_dir}/${module}.pc"
      @ONLY
    )
  endforeach()
endfunction()

if(DEFINED CMAKE_SCRIPT_MODE_FILE)
  if(NOT DEFINED TIKTOKEN_C_VERSION OR NOT DEFINED OUTPUT_DIR OR
     NOT DEFINED TIKTOKEN_C_STATIC_LIBS)
    message(FATAL_ERROR
      "TIKTOKEN_C_VERSION, TIKTOKEN_C_STATIC_LIBS, and OUTPUT_DIR are required")
  endif()
  get_filename_component(CMAKE_INSTALL_PREFIX "${OUTPUT_DIR}" ABSOLUTE)
  tiktoken_c_configure_package("${OUTPUT_DIR}" "${TIKTOKEN_C_VERSION}"
    "." "." "." "." "." "${TIKTOKEN_C_STATIC_LIBS}")
endif()
