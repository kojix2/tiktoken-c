# tiktoken-c

[![build](https://github.com/kojix2/tiktoken-c/actions/workflows/build.yml/badge.svg)](https://github.com/kojix2/tiktoken-c/actions/workflows/build.yml)
[![Lines of Code](https://img.shields.io/endpoint?url=https%3A%2F%2Ftokei.kojix2.net%2Fbadge%2Fgithub%2Fkojix2%2Ftiktoken-c%2Flines)](https://tokei.kojix2.net/github/kojix2/tiktoken-c)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/kojix2/tiktoken-c)

C and C++ access to [tiktoken-rs](https://github.com/zurawiki/tiktoken-rs) 0.12.2.

## Quick start

Extract a [release archive](https://github.com/kojix2/tiktoken-c/releases) for
Linux (x86-64 or arm64), macOS arm64, or Windows x86-64. For a source build,
follow the [installation guide](docs/installation.md#install-from-source).

In your application's `CMakeLists.txt`:

```cmake
find_package(tiktoken-c CONFIG REQUIRED)
target_link_libraries(app PRIVATE tiktoken-c::tiktoken-c)
```

Configure the application with `"-DCMAKE_PREFIX_PATH=/path/to/tiktoken-c"`,
using the archive root or install prefix.

On Unix, you can run the bundled C and C++ examples with Meson:

```sh
meson setup build-examples examples "-Dpkg_config_path=/path/to/tiktoken-c"
meson test -C build-examples
```

See the [installation guide](docs/installation.md) for Windows, source installs,
and shared or static linking.

## API

Include `<tiktoken.h>` from the same release as the library. See
[the C example](examples/count_tokens.c), [the C++11 example](examples/count_tokens.cpp),
or the [API guide](docs/api.md) for input and ownership rules.

[Development and tests](docs/development.md) · [MIT license](LICENSE.txt)
