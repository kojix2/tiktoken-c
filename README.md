# tiktoken-c

C and C++ access to [tiktoken-rs](https://github.com/zurawiki/tiktoken-rs) 0.12.2.

## Install

Extract a [release archive](https://github.com/kojix2/tiktoken-c/releases) for
Linux x86-64, macOS arm64, or Windows x86-64. It includes the header, shared and
static libraries, CMake metadata, Unix pkg-config metadata, and examples.

To install from a checkout, use Rust, Cargo, CMake 3.19+, and a native C toolchain
(MSVC on Windows):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
cmake --install build --config Release --prefix /path/to/tiktoken-c
```

The install puts headers in `include/`, libraries and package metadata in
`lib/` (or `CMAKE_INSTALL_LIBDIR`), and Windows DLLs in `bin/`. Both the regular
and logging-enabled libraries are built. For a non-default Rust target, pass
`-DTIKTOKEN_C_CARGO_TARGET=<target-triple>` at configure time.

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

Use the archive root or install prefix for `CMAKE_PREFIX_PATH`. To select a
specific library, use `tiktoken-c::shared`, `tiktoken-c::static`,
`tiktoken-c::shared-logging`, or `tiktoken-c::static-logging`.

For Windows shared linking, put the selected DLL next to the executable or
add its directory to `PATH`. The regular DLL is in the archive root or the
install prefix's `bin/` directory. The logging DLL is in the corresponding
`logging/` subdirectory.

## Meson

On Unix, add this dependency to your application:

```meson
tiktoken = dependency('tiktoken-c', method: 'pkg-config')
executable('app', 'app.c', dependencies: tiktoken)
```

Pass `"-Dpkg_config_path=/path/to/tiktoken-c"` to `meson setup` for an archive.
For a source installation, point it to `lib/pkgconfig` under the prefix, or
the `pkgconfig` directory under your chosen library directory.

On Windows, use MSVC and the CMake package:

```meson
tiktoken = dependency('tiktoken-c', method: 'cmake',
  modules: ['tiktoken-c::tiktoken-c'])
```

Pass `--vsenv "-Dcmake_prefix_path=C:/path/to/tiktoken-c"` to `meson setup`
and set the DLL search path as described above. For static linking, use
`tiktoken-c-static` with pkg-config or `tiktoken-c::static` with CMake.
On Unix, the logging modules are `tiktoken-c-logging` and
`tiktoken-c-logging-static`.

To build and run the bundled examples, run `meson setup build-examples examples`
with the appropriate options above, then `meson test -C build-examples`. Pass
`-Dprefer_static=true` to build the examples with the static library.

## C and C++ API

Use `#include <tiktoken.h>`. The [header](tiktoken.h) documents signatures,
return values, and ownership. Use the header and library from the same release
because the C ABI can change.

- [Count tokens in C](examples/count_tokens.c) reuses a tokenizer, calls
  `tiktoken_corebpe_count_ordinary()`, and checks for `SIZE_MAX`.
- [Encode and decode in C++11](examples/count_tokens.cpp) uses `std::unique_ptr`
  with the library's cleanup functions.
- [Count chat tokens](examples/count_chat_tokens.c) estimates remaining context
  capacity. Apply the model's separate output limit when setting a generation cap.

Pass NUL-terminated UTF-8 to text arguments. Use `std::string::c_str()` in
C++ and copy a `std::string_view` or length-delimited buffer to a terminated
string first. The first NUL byte ends the input.

| Result | Cleanup |
| --- | --- |
| `CoreBPE *` | `tiktoken_destroy_corebpe()` |
| Chat message handle | `tiktoken_chat_message_destroy()` |
| Token array or decoded buffer | `tiktoken_free()` |
| Version string, model name array, estimate source | Library-owned |

Encode returns `NULL` with length zero on failure or for an empty sequence.
Decode accepts `(NULL, 0)` as an empty sequence and returns an owned result on
success. Byte decode returns `NULL` and sets the optional length to zero on
failure. Read-only operations may share a `CoreBPE` across threads. Destroy
the handle after all calls finish.

## Tests

```sh
cargo test
cargo test --all-features
cargo build
(cd test && ./test.sh)  # Unix C integration tests
```

[Crystal bindings](https://github.com/kojix2/tiktoken-cr) are maintained separately.
[MIT license](LICENSE.txt).
