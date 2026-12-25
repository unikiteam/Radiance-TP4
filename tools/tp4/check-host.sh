#!/bin/sh
# Linux CPU regression checks. Configure a separate HIP-free build by default.
set -eu
cd "$(dirname "$0")/../.."
build=${TP4_HOST_BUILD:-build-tp4-host}
if [ ! -f "$build/CMakeCache.txt" ]; then
    cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=OFF -DRAD_BUILD_TESTS=ON
fi
cmake --build "$build" --parallel "${JOBS:-4}" --target radiance libref radtest_rows \
    deepseek41 mistrallarge5 museglimmer qwen4exp_fp8 arch_test mem_test \
    deepseek41_test mistrallarge5_test mistrallarge5_sdsa_test museglimmer_test \
    rad_suite_sched rad_suite_server
export RADIANCE_HOME="$(cd "$build/radiance_home" && pwd)"
for profile in configs/concurrency/*.yaml; do
    "$build/bin/radiance" --config "$profile" --check
done
python3 -B -m unittest discover -s tools/tp4
ctest --test-dir "$build" --output-on-failure --no-tests=error \
    -R '^(arch_test|mem_test|deepseek41_test|mistrallarge5_test|mistrallarge5_sdsa_test|museglimmer_test|sched_test|server_test|lifecycle_test|dashboard_test|stream_test)$'
