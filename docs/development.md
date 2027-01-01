# Development and tests

From a checkout, run the Rust tests with and without logging:

```sh
cargo test
cargo test --all-features
```

To run the C integration test on Unix:

```sh
cargo build
(cd test && ./test.sh)

cargo build --release
(cd test && BUILD_DIR=release ./test.sh)
```

To test an extracted archive or a source install with CMake, set the archive
root or install prefix as `CMAKE_PREFIX_PATH`:

```sh
cmake -S test/cmake -B build-package-test "-DCMAKE_PREFIX_PATH=/path/to/tiktoken-c"
cmake --build build-package-test --config Release
ctest --test-dir build-package-test -C Release --output-on-failure
```

The [installation guide](installation.md#meson) shows how to run the Meson
examples. [Crystal bindings](https://github.com/kojix2/tiktoken-cr) are
maintained separately.
