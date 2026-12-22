# CPU binding tests — 35 tests aligned with Python and Lua
# Run with:
#   LD_LIBRARY_PATH=build/backends/cpu julia tests/cpu/julia/test_cpu_basic.jl

push!(LOAD_PATH, joinpath(@__DIR__, "..", "..", "..", "bindings", "julia"))
push!(LOAD_PATH, joinpath(@__DIR__, "..", "..", "..", "build", "bindings", "julia"))

using Insight

passed = 0
failed = 0

function check(name, cond)
    global passed, failed
    if cond
        passed += 1
    else
        failed += 1
        println("FAIL: $name")
    end
end

function approx(a, b; atol=1e-5)
    return Base.abs(Float64(a) - Float64(b)) < atol
end

# ============================================================================
# Creation (7 tests)
# ============================================================================
println("=== Creation ===")

a = Insight.zeros([2, 3], Insight.float32)
check("zeros", Insight.numel(a) == 6)

a = Insight.ones([2, 3], Insight.float32)
check("ones", Insight.numel(a) == 6)

a = Insight.full([2, 3], 7.0, Insight.float32)
check("full", Insight.numel(a) == 6)

a = Insight.eye(3)
check("eye", Insight.numel(a) == 9)

a = Insight.arange(0.0, 10.0, 1.0, Insight.float32)
check("arange", Insight.numel(a) == 10)

a = Insight.linspace(0.0, 1.0, 5, Insight.float64)
check("linspace", Insight.numel(a) == 5)

a = Insight.from_data([1.5, 2.5, 3.5])
check("from_data", Insight.numel(a) == 3)

# ============================================================================
# Arithmetic (5 tests)
# ============================================================================
println("=== Arithmetic ===")

a = Insight.from_data([1.0, 2.0, 3.0])
b = Insight.from_data([4.0, 5.0, 6.0])

c = Insight.add(a, b)
check("add", Insight.numel(c) == 3)

c = Insight.sub(a, b)
check("sub", Insight.numel(c) == 3)

c = Insight.mul(a, b)
check("mul", Insight.numel(c) == 3)

c = Insight.div(a, b)
check("div", Insight.numel(c) == 3)

c = Insight.negative(a)
check("neg", Insight.numel(c) == 3)

# ============================================================================
# Unary (5 tests)
# ============================================================================
println("=== Unary ===")

a = Insight.from_data([-3.0, -1.0, 0.0, 2.0, 4.0])
b = Insight.abs(a)
check("abs", Insight.numel(b) == 5)

a = Insight.from_data([1.0, 4.0, 9.0, 16.0])
b = Insight.sqrt(a)
check("sqrt", Insight.numel(b) == 4)

a = Insight.from_data([0.0, 1.0, 2.0])
b = Insight.exp(a)
check("exp", Insight.numel(b) == 3)

a = Insight.from_data([1.0, 2.0, 3.0])
b = Insight.log(a)
check("log", Insight.numel(b) == 3)

a = Insight.from_data([0.0, 0.5, 1.0])
b = Insight.sin(a)
check("sin", Insight.numel(b) == 3)

# ============================================================================
# Reduction (5 tests)
# ============================================================================
println("=== Reduction ===")

a = Insight.from_data([1.0, 2.0, 3.0, 4.0])

s = Insight.sum(a)
check("sum", Insight.numel(s) == 1)

m = Insight.mean(a)
check("mean", Insight.numel(m) == 1)

a = Insight.from_data([3.0, 1.0, 4.0, 1.0, 5.0])
m = Insight.max(a)
check("max", Insight.numel(m) == 1)

m = Insight.min(a)
check("min", Insight.numel(m) == 1)

a = Insight.from_data([1.0, 5.0, 3.0, 2.0])
m = Insight.argmax(a)
check("argmax", Insight.numel(m) == 1)

# ============================================================================
# Comparison (4 tests)
# ============================================================================
println("=== Comparison ===")

a = Insight.from_data([1.0, 2.0, 3.0])
b = Insight.from_data([1.0, 0.0, 3.0])
c = Insight.equal(a, b)
check("equal", Insight.numel(c) == 3)

a = Insight.from_data([3.0, 1.0, 5.0])
b = Insight.from_data([2.0, 4.0, 5.0])
c = Insight.greater(a, b)
check("greater", Insight.numel(c) == 3)

c = Insight.less(a, b)
check("less", Insight.numel(c) == 3)

a_bool = Insight.from_data([1, 1, 0], Insight.bool)
b_bool = Insight.from_data([1, 0, 0], Insight.bool)
try
    local c = Insight.logical_and(a_bool, b_bool)
    check("logical_and", Insight.numel(c) == 3)
catch e
    println("SKIP: logical_and (not exposed in binding)")
end

# ============================================================================
# Manipulation (3 tests)
# ============================================================================
println("=== Manipulation ===")

a = Insight.arange(0.0, 6.0, 1.0, Insight.float64)
b = Insight.reshape(a, [2, 3])
check("reshape", Insight.numel(b) == 6)

a = Insight.from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
a = Insight.reshape(a, [2, 3])
b = Insight.transpose(a)
check("transpose", Insight.numel(b) == 6)

a = Insight.zeros(Int64[1, 3, 1], Insight.float64)
try
    local b = Insight.squeeze(a)
    check("squeeze", Insight.numel(b) == 3)
catch e
    println("SKIP: squeeze (not exposed in binding)")
end

# ============================================================================
# Linalg (3 tests)
# ============================================================================
println("=== Linalg ===")

a = Insight.from_data([1.0, 2.0, 3.0, 4.0])
a = Insight.reshape(a, [2, 2])
b = Insight.from_data([5.0, 6.0, 7.0, 8.0])
b = Insight.reshape(b, [2, 2])

c = Insight.matmul(a, b)
check("matmul", Insight.numel(c) == 4)

# det/inv may fail without OpenBLAS
try
    local d = Insight.det(a)
    check("det", Insight.numel(d) == 1)
catch e
    println("SKIP: det (requires OpenBLAS)")
end

try
    local b = Insight.inv(a)
    check("inv", Insight.numel(b) == 4)
catch e
    println("SKIP: inv (requires OpenBLAS)")
end

# ============================================================================
# FFT (2 tests)
# ============================================================================
println("=== FFT ===")

x = Insight.from_data([1.0, 2.0, 3.0, 4.0])
y = Insight.fft(x)
check("fft", Insight.numel(y) == 4)

z = Insight.ifft(y)
check("ifft", Insight.numel(z) == 4)

# ============================================================================
# Signal (1 test)
# ============================================================================
println("=== Signal ===")

w = Insight.signal.hann(16)
check("hann", Insight.numel(w) == 16)

# ============================================================================
# Device transfers and selection
# ============================================================================
a = Insight.ones(Int64[3], Insight.float32)
if Insight.gpu_count() > 0
    gpu = Insight.GPUPlace(0)
    host = Insight.to(Insight.to(a, gpu), Insight.CPUPlace())
    check("gpu_roundtrip", Insight.item(host, 0) == 1.0)
    try
        Insight.set_device(gpu)
        check("set_device_gpu", Insight.get_device() == gpu)
    finally
        Insight.set_device(Insight.CPUPlace())
    end
else
    try
        Insight.to(a, Insight.GPUPlace(0))
        check("gpu_throws_without_backend", false)
    catch
        check("gpu_throws_without_backend", true)
    end
    try
        Insight.set_device(Insight.GPUPlace(0))
        check("set_device_gpu_throws", false)
    catch
        check("set_device_gpu_throws", true)
    end
end

# ============================================================================
# Results
# ============================================================================
println("\n" * "="^40)
println("Results: $passed passed, $failed failed")
if failed > 0
    exit(1)
end
