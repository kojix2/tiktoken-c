# Installation

## Release archives

Download the archive for your platform from
[GitHub Releases](https://github.com/kojix2/tiktoken-c/releases).
The archives target Linux (x86-64 and arm64), macOS arm64, and Windows x86-64.
The Linux arm64 archive ends in `linux-aarch64.tar.gz` and is built and tested
on Ubuntu 22.04 (glibc 2.35).

Each archive includes the public header, shared and static libraries, CMake
metadata, Unix pkg-config metadata, and runnable examples. Regular libraries are
in the archive root. Logging-enabled libraries are in `logging/`.

## Install from source

Install Rust and Cargo, CMake 3.19 or later, and a C toolchain for your target
(MSVC on Windows). From the checkout:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
cmake --install build --config Release --prefix /path/to/tiktoken-c
```

The build produces the regular and logging-enabled Rust release libraries.
Headers go under `include/` and libraries plus package metadata under `lib/`
or the configured `CMAKE_INSTALL_LIBDIR`. Windows DLLs go under `bin/`. Logging
variants use a `logging/` subdirectory under their respective library and
runtime directories. For a non-default Rust target, configure with
`-DTIKTOKEN_C_CARGO_TARGET=<target-triple>` and use a matching C toolchain.

Use `cargo build --release` to build the regular variant directly with Cargo.

## CMake

In your application's `CMakeLists.txt`:

```cmake
find_package(tiktoken-c CONFIG REQUIRED)
target_link_libraries(app PRIVATE tiktoken-c::tiktoken-c)
```

```sh
cmake -S . -B build "-DCMAKE_PREFIX_PATH=/path/to/tiktoken-c"
cmake --build build --config Release
```

Pass the archive root or installed prefix as `CMAKE_PREFIX_PATH`.

| Target | Library |
| --- | --- |
| `tiktoken-c::tiktoken-c` | Shared if available, otherwise static |
| `tiktoken-c::shared` | Shared |
| `tiktoken-c::static` | Static, with required system libraries |
| `tiktoken-c::shared-logging` | Shared with logging |
| `tiktoken-c::static-logging` | Static with logging |

For Windows shared linking, place the chosen DLL next to your executable or
add its directory to `PATH`. The regular DLL is in the archive root or the
install prefix's `bin/`. The logging DLL is in the corresponding `logging/`
directory.

## Meson

On Unix, add the pkg-config dependency:

```meson
tiktoken = dependency('tiktoken-c', method: 'pkg-config')
executable('app', 'app.c', dependencies: tiktoken)
```

Pass the archive root as `-Dpkg_config_path`. For a source installation, pass
`lib/pkgconfig` under the install prefix, or the `pkgconfig` directory under
your chosen library directory. The other package names are `tiktoken-c-static`,
`tiktoken-c-logging`, and `tiktoken-c-logging-static`.

On Windows, use MSVC with the CMake backend:

```meson
tiktoken = dependency('tiktoken-c', method: 'cmake',
  modules: ['tiktoken-c::tiktoken-c'])
```

Pass the archive root or install prefix as `-Dcmake_prefix_path`. To link
statically, select the `tiktoken-c::static` target.

From the extracted archive or a source checkout, build and run the C and C++
examples. On Unix:

```sh
meson setup build-examples examples "-Dpkg_config_path=/path/to/tiktoken-c"
meson test -C build-examples
```

On Windows, in PowerShell with the DLL directory set for the chosen layout:

```powershell
$env:Path = "C:/path/to/tiktoken-c;" + $env:Path
meson setup --vsenv build-examples examples "-Dcmake_prefix_path=C:/path/to/tiktoken-c"
meson test -C build-examples
```

For a source installation, use the install prefix in `cmake_prefix_path` and
add its `bin/` directory to `PATH`. Use `-Dprefer_static=true` to run the
bundled examples with the static library.

## Unix compiler and pkg-config

With the archive root on `PKG_CONFIG_PATH`, build the bundled example:

```sh
export PKG_CONFIG_PATH=/path/to/tiktoken-c
cc examples/count_tokens.c $(pkg-config --cflags --libs tiktoken-c-static) -o count-tokens
./count-tokens
```

Use CMake or Meson if your installation path contains spaces. For shared
linking, select `tiktoken-c` and put its library directory on the runtime search
path, such as `LD_LIBRARY_PATH` on Linux or `DYLD_LIBRARY_PATH` on macOS.
For the logging library, use its `logging/` directory at runtime.
