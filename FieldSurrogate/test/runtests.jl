using Test, LinearAlgebra, Random, Lux
using FieldSurrogate

@testset "PCA basis fitted on training columns only" begin
    rng = Random.Xoshiro(1); N, n, K = 2000, 20, 4
    B = Matrix(qr(randn(rng, N, K)).Q)[:, 1:K]; C = randn(rng, K, n); off = randn(rng, N)
    Y = Float32.(B * C .+ off)
    U, m = fit_pca(Y, collect(1:n), K)
    @test maximum(abs.(U' * U - I)) < 1e-8                       # orthonormal basis
    Chat = project(U, m, Y, collect(1:n)); recon = m .+ U * Chat'
    @test norm(recon .- Y) / norm(Y .- m) < 1e-4                  # rank-K data is reproduced
end

@testset "input features" begin
    rng = Random.Xoshiro(2); X = vcat(10 .^ (rand(rng, 9, 12) .* 2 .- 3), rand(rng, 1, 12) .* 0.03)
    F, lo, hi = features(X, collect(1:12))
    @test all(-1 - 1e-9 .<= F .<= 1 + 1e-9) && isapprox(minimum(F), -1; atol=1e-9) && isapprox(maximum(F), 1; atol=1e-9)
end

@testset "network size" begin
    model = build_mlp(10, 64, 128, 3)                             # the final architecture
    @test Lux.parameterlength(model) == 42_688                     # weights and biases, as reported in the thesis
    ps, st = Lux.setup(Random.Xoshiro(3), model); out, _ = Lux.apply(model, randn(Float32, 10, 5), ps, st)
    @test size(out) == (64, 5)
end

@testset "nerve-line sampling is exact for a linear field" begin
    pts = [(x, y, z) for x in 0.0:4.0, y in 0.0:2.0, z in 0.0:2.0] |> vec
    g = hcat([collect(p) for p in pts]...)
    V = [p[1] + 2p[2] + 3p[3] for p in pts]
    W = nerve_operator(g, (0.0, 0.0, 0.0), (4.0, 2.0, 2.0), 9)
    f = range(0, 1; length=9)
    @test W * V ≈ 14 .* f
end
