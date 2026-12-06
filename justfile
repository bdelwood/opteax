set positional-arguments

native := "src/opteax/csrc/optix_ffi.cpp src/opteax/csrc/params.h src/opteax/csrc/shaders.cu src/opteax/csrc/kernels.cu"
build_dir := "build/cp312-abi3-linux_x86_64"

default:
    @just --list

# Native build runs without isolation against this environment's jaxlib headers, so
# install build dependencies first and sync the editable package second.

# Provision the environment and compile the native extension.
sync *args:
    uv sync --no-install-project --all-groups "$@"
    uv sync --all-groups "$@"

# Check Python and C++ lint and formatting.
lint:
    uv run --no-sync ruff check src tests benchmarks
    uv run --no-sync ruff format --check src tests benchmarks
    clang-format --dry-run --Werror {{ native }}

# Apply Python and C++ lint fixes and formatting in place.
fmt:
    uv run --no-sync ruff check --fix src tests benchmarks
    uv run --no-sync ruff format src tests benchmarks
    clang-format -i {{ native }}

# Type-check Python sources with pyrefly.
types:
    uv run --no-sync pyrefly check

# Run clang-tidy on the C++ extension using CMake's compile database.
tidy:
    clang-tidy -p {{ build_dir }} src/opteax/csrc/optix_ffi.cpp

# Run the GPU test suite (requires an NVIDIA RTX GPU).
test *args:
    uv run --no-sync pytest "$@"

# Run all pre-commit hooks across the repository.
pre-commit:
    uv run --no-sync pre-commit run --all-files

# Build sdist and wheel without build isolation.
build:
    uv build --clear --no-build-isolation
