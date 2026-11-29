#!/usr/bin/env julia
# nn_fulldom_final.jl - full-domain surrogate NN for the COMSOL common-grid potential data, usable for ANY held-out group(s).
#
# What it is (meeting requirements M09/M13/M14/Roadmap): a plain dense network, single-electrode input
#   (9 tissue parameters + ex) -> the voltage on the whole common grid (Re;Im, 224576 values). Multi-electrode cases = superposition
#   outside the network. Output layer = fixed PCA basis of the TRAINING fields (a linear last layer), the MLP predicts K coefficients.
# Evidence behind the settings: experiments/ (9-fold and 10-fold group-wise cross-validation, ablations; see RESULTS.md).
# Method reference: POD/PCA + neural-network coefficient regression (Hesthaven & Ubbiali, JCP 2018; Bhattacharya et al., SMAI-JCM 2021).
#
# Three ways to run (all print errors over the whole field, ALONG THE NERVE LINES, a training-split legacy "% of range" point diagnostic,
# correlation, and the mean-field baseline; an extrapolation flag marks test groups whose parameters lie outside the training range):
#   1) hold out chosen groups:        --test-groups 8,33,42
#   2) hold out EVERY group once:     --cv-folds 10         (the evidence that it works for any group)
#   3) final model on all 50 groups:  --test-groups none    (saves final_model.jld2, use predict_fields() for new parameters)
#
#   julia --threads=4 nn_fulldom_final.jl --cache <dataset_cache_v2.jld2> --out-dir <dir> --test-groups 8,33,42
#   julia --threads=2 nn_fulldom_final.jl --cache <...> --out-dir <dir> --cv-folds 10 --seeds 2
# options: --k 64 --epochs 2500 --width 128 --depth 3 --wd 0.3 --seeds 5 --lr 0.003 --batch 64 --curve 1 --cv-seed 2026
using JLD2, LinearAlgebra, SparseArrays, Statistics, Random, Printf, CSV, DataFrames, Lux, Optimisers, Zygote, Dates

const N_GRID = 112_288
const NERVES = Dict("surface" => ((-0.075, 0.0, 0.021), (0.075, 0.0, 0.021)),
                    "deep"    => ((-0.075, 0.0, 0.014), (0.075, 0.0, 0.014)))
const N_NERVE = 200
const CHUNK = 16384
const FEATURE_DEFINITION = "log10(Ts, Tf, Tm, sigma_skin, sigma_fat, sigma_muscle_par, sigma_muscle_perp, eps_fat, eps_skin), then ex; min-max scaling fitted on training groups only"
const METRIC_DEFINITIONS = Dict(
    "complex_relative_l2" => "Per configuration: norm([Re_pred; Im_pred] - [Re_true; Im_true]) / norm([Re_true; Im_true]) in raw volts.",
    "real_relative_l2" => "Per configuration: norm(Re_pred - Re_true) / norm(Re_true) in raw volts.",
    "imaginary_relative_l2" => "Per configuration: norm(Im_pred - Im_true) / norm(Im_true) in raw volts.",
    "pointwise_relative" => "Pointwise complex amplitude error divided by true amplitude, only where amplitude exceeds max(1e-12 V, 0.1% of that configuration maximum).",
    "legacy_point_metric" => "Diagnostic only: complex error at the first nerve point divided by the training-group V_real range at ex=0. It is not a held-out accuracy metric and is not comparable with complex relative-L2."
)

package_version(m) = try string(Base.pkgversion(m)) catch; "unknown" end
library_versions() = Dict(string(m) => package_version(m) for m in (Lux, Optimisers, Zygote, JLD2, CSV, DataFrames))
file_identity(path) = Dict("path" => abspath(path), "bytes" => filesize(path), "mtime" => string(stat(path).mtime))
function write_run_manifest(dir, ctx, o, train_groups, test_groups; fold=nothing)
    dir === nothing && return
    open(joinpath(dir, "run_manifest.txt"), "w") do io
        println(io, "created_at=", Dates.now())
        println(io, "cache_identity=", ctx.cache_identity)
        println(io, "train_groups=", join(sort(train_groups), ","))
        println(io, "test_groups=", join(sort(test_groups), ","))
        fold === nothing || println(io, "fold=", fold)
        println(io, "ensemble_seeds=", join(1:o["seeds"], ","))
        println(io, "julia_version=", VERSION)
        println(io, "library_versions=", library_versions())
        println(io, "feature_definition=", FEATURE_DEFINITION)
        println(io, "metric_definitions=", METRIC_DEFINITIONS)
        println(io, "configuration=", Dict(k => v for (k, v) in o if k != "test-list"))
    end
end

function options(args)
    o = Dict{String,Any}("cache" => "", "out-dir" => "", "test-groups" => "8,33,42", "cv-folds" => 0, "cv-seed" => 2026, "act" => "gelu", "folds-file" => "", "max-folds" => 0, "skip" => 0, "k" => 64,
                         "epochs" => 2500, "width" => 128, "depth" => 3, "wd" => 0.3, "seeds" => 5, "lr" => 3e-3, "batch" => 64, "curve" => 1)
    i = 1
    while i <= length(args)
        k = replace(args[i], r"^--" => ""); haskey(o, k) || error("unknown option $(args[i])")
        i < length(args) || error("missing value for $(args[i])")
        o[k] = o[k] isa String ? args[i+1] : o[k] isa Int ? parse(Int, args[i+1]) : parse(Float64, args[i+1]); i += 2
    end
    isempty(o["cache"]) && error("--cache required"); isempty(o["out-dir"]) && error("--out-dir required")
    o["test-list"] = lowercase(o["test-groups"]) == "none" ? Int[] : parse.(Int, split(o["test-groups"], ","))
    o
end

# ---- nerve sampling: trilinear interpolation on the regular common grid (232 x 24 x 24 positions, 112288 present) ----
function nerve_operator(grid, p1, p2, n)
    r9(v) = round(v; digits=9)
    xs = sort(unique(r9.(grid[1, :]))); ys = sort(unique(r9.(grid[2, :]))); zs = sort(unique(r9.(grid[3, :])))
    ix = Dict(v => i for (i, v) in enumerate(xs)); iy = Dict(v => i for (i, v) in enumerate(ys)); iz = Dict(v => i for (i, v) in enumerate(zs))
    node = Dict{NTuple{3,Int},Int}((ix[r9(grid[1, j])], iy[r9(grid[2, j])], iz[r9(grid[3, j])]) => j for j in 1:size(grid, 2))
    I = Int[]; J = Int[]; V = Float64[]
    for t in 1:n
        f = (t - 1) / (n - 1); p = ntuple(d -> p1[d] + f * (p2[d] - p1[d]), 3)
        a = clamp(searchsortedlast(xs, p[1]), 1, length(xs) - 1); b = clamp(searchsortedlast(ys, p[2]), 1, length(ys) - 1)
        c = clamp(searchsortedlast(zs, p[3]), 1, length(zs) - 1)
        fx = (p[1] - xs[a]) / (xs[a+1] - xs[a]); fy = (p[2] - ys[b]) / (ys[b+1] - ys[b]); fz = (p[3] - zs[c]) / (zs[c+1] - zs[c])
        for dx in 0:1, dy in 0:1, dz in 0:1
            w = (dx == 1 ? fx : 1 - fx) * (dy == 1 ? fy : 1 - fy) * (dz == 1 ? fz : 1 - fz)
            j = get(node, (a + dx, b + dy, c + dz), 0)
            j == 0 && error("nerve point $t needs a grid corner that is not in the dataset")
            push!(I, t); push!(J, j); push!(V, w)
        end
    end
    sparse(I, J, V, n, size(grid, 2))
end
nerve_voltage(W, Yf) = complex.(W * Yf[1:N_GRID, :], W * Yf[N_GRID+1:end, :])   # 200 x ncfg complex

# ---- PCA basis on raw volts, memory-safe: everything in row chunks (machine has little RAM), Float64 accumulation ----
chunks(N) = [lo:min(lo + CHUNK - 1, N) for lo in 1:CHUNK:N]
function fit_pca(Y, tr, K)
    N = size(Y, 1); n = length(tr); Gm = zeros(Float64, n, n); m = zeros(Float64, N)
    for r in chunks(N)
        B = Float64.(view(Y, r, tr)); Gm .+= B' * B; m[r] .= vec(mean(B; dims=2))
    end
    cm = mean(Gm; dims=1); Gc = Gm .- cm .- cm' .+ mean(Gm)
    F = eigen(Symmetric(Gc)); o = sortperm(F.values; rev=true)[1:K]
    Wp = F.vectors[:, o] ./ sqrt.(F.values[o])'
    U = Matrix{Float64}(undef, N, K)
    for r in chunks(N); U[r, :] = (Float64.(view(Y, r, tr)) .- m[r]) * Wp; end
    @printf("PCA: K=%d on %d configs, max|U'U-I| = %.1e\n", K, n, maximum(abs.(U' * U - I)))
    U, m
end
function project(U, m, Y, idx)                       # coefficients (n x K) of configurations idx
    C = zeros(length(idx), size(U, 2))
    for r in chunks(size(Y, 1)); C .+= (U[r, :]' * (Float64.(view(Y, r, idx)) .- m[r]))'; end
    C
end
function row_std(Y, idx)
    s = zeros(size(Y, 1)); for r in chunks(size(Y, 1)); s[r] .= vec(std(Float64.(view(Y, r, idx)); dims=2)); end
    max.(s, 1e-8)
end

function features(X, ref; lo=nothing, hi=nothing)
    F = copy(X); F[1:9, :] .= log10.(F[1:9, :])
    if lo === nothing
        lo = vec(minimum(F[:, ref]; dims=2)); hi = vec(maximum(F[:, ref]; dims=2))
    end
    (2 .* (F .- lo) ./ max.(hi .- lo, 1e-12) .- 1), lo, hi
end

const ACTS = Dict("gelu" => gelu, "relu" => relu, "tanh" => tanh)
function build_mlp(nin, K, width, depth; skip=false, act=gelu)
    layers = Any[Lux.Dense(nin => width, act)]
    for _ in 2:depth; push!(layers, Lux.Dense(width => width, act)); end
    push!(layers, Lux.Dense(width => K)); net = Lux.Chain(layers...)
    skip ? Lux.Parallel(+, net, Lux.Dense(nin => K)) : net      # optional plain linear skip (helps extrapolation)
end

# on_epoch(ep, predict_fn, train_loss) is called every `every` epochs (monitoring only - never used for selection)
function train_mlp(Ftr, Ctr, o, seed; on_epoch=nothing, every=25)
    s = sqrt(mean(abs2, Ctr)); Y = Float32.((Ctr ./ s)'); Xt = Float32.(Ftr)
    model = build_mlp(size(Xt, 1), size(Y, 1), o["width"], o["depth"]; skip=o["skip"] == 1, act=ACTS[o["act"]]); rng = Random.Xoshiro(seed)
    ps, st = Lux.setup(rng, model)
    opt = Optimisers.setup(Optimisers.AdamW(eta=Float32(o["lr"]), lambda=Float32(o["wd"])), ps)
    n = size(Xt, 2); bs = o["batch"]; total = o["epochs"] * cld(n, bs); step = 0
    for ep in 1:o["epochs"]
        perm = shuffle(rng, 1:n); lsum = 0.0
        for i in 1:bs:n
            ids = perm[i:min(i + bs - 1, n)]; xb = Xt[:, ids]; yb = Y[:, ids]; step += 1
            Optimisers.adjust!(opt, Float32(o["lr"] * 0.5 * (1 + cos(pi * step / total)) + 1e-6))
            l, g = Zygote.withgradient(p -> mean(abs2, first(Lux.apply(model, xb, p, st)) .- yb), ps)
            opt, ps = Optimisers.update!(opt, ps, g[1]); lsum += l * length(ids)
        end
        if on_epoch !== nothing && (ep % every == 0 || ep == 1)
            on_epoch(ep, F -> Float64.(first(Lux.apply(model, Float32.(F), ps, st))') .* s, lsum / n)
        end
    end
    (model=model, ps=ps, st=st, s=s)
end
predict_coef(net, F) = Float64.(first(Lux.apply(net.model, Float32.(F), net.ps, net.st))') .* net.s

# ---- metrics ----
summary_stats(v) = (mean=mean(v), median=median(v), p95=quantile(v, 0.95), max=maximum(v))

function field_metrics(Yhat, Ytrue, ystd)
    rel2 = Float64[]; rel_re = Float64[]; rel_im = Float64[]; pw = Float64[]; mae = 0.0; mse = 0.0; nmse = 0.0
    for i in 1:size(Ytrue, 2)
        yh = view(Yhat, :, i); yt = view(Ytrue, :, i)
        yr, yi = yh[1:N_GRID], yh[N_GRID+1:end]; tr, ti = yt[1:N_GRID], yt[N_GRID+1:end]
        push!(rel2, norm(yh - yt) / norm(yt))
        push!(rel_re, norm(yr - tr) / norm(tr))
        push!(rel_im, norm(yi - ti) / norm(ti))
        err = hypot.(yr .- tr, yi .- ti); amp = hypot.(tr, ti)
        keep = amp .> max(1e-12, 0.001 * maximum(amp)); append!(pw, err[keep] ./ amp[keep])
        mae += mean(err); mse += mean(abs2, err); nmse += mean(abs2, (yh .- yt) ./ ystd)
    end
    n = size(Ytrue, 2); c, r, im = summary_stats(rel2), summary_stats(rel_re), summary_stats(rel_im)
    imag_energy_fraction = sum(abs2, view(Ytrue, N_GRID+1:size(Ytrue, 1), :)) / sum(abs2, Ytrue)
    (rel_l2_mean=c.mean, rel_l2_median=c.median, rel_l2_p95=c.p95, rel_l2_max=c.max,
     real_rel_l2_mean=r.mean, real_rel_l2_median=r.median, real_rel_l2_p95=r.p95, real_rel_l2_max=r.max,
     imag_rel_l2_mean=im.mean, imag_rel_l2_median=im.median, imag_rel_l2_p95=im.p95, imag_rel_l2_max=im.max,
     imag_energy_fraction=imag_energy_fraction, complex_mae=mae / n, complex_mse=mse / n, complex_rmse=sqrt(mse / n),
     normalized_mse=nmse / n, median_relative=median(pw), p95_relative=quantile(pw, 0.95),
     correlation=cor(vec(Yhat), vec(Ytrue))), rel2
end

function loss_curve(ctx, dev, o)       # monitoring run: 5 groups of the training data held out, seed 1
    X, Y, groups = ctx.X, ctx.Y, ctx.groups
    rng = Random.Xoshiro(7); gs = shuffle(rng, unique(groups[dev])); vg = gs[1:5]
    tr = filter(j -> !(groups[j] in vg), dev); va = filter(j -> groups[j] in vg, dev)
    U, m = fit_pca(Y, tr, o["k"]); Ctr = project(U, m, Y, tr); Cva = project(U, m, Y, va)
    F, _, _ = features(X, tr); Yva = Float64.(Y[:, va])
    cn2 = vec(sum(abs2, Yva .- m; dims=1)); yn = vec(norm.(eachcol(Yva)))
    rows = NamedTuple[]
    cb = function (ep, predf, tl)
        Chat = predf(F[:, va]); e2 = cn2 .- 2 .* vec(sum(Chat .* Cva; dims=2)) .+ vec(sum(abs2, Chat; dims=2))
        push!(rows, (epoch=ep, train_loss=tl, val_rel_l2=mean(sqrt.(max.(e2, 0)) ./ yn)))
    end
    train_mlp(F[:, tr], Ctr, o, 1; on_epoch=cb)
    DataFrame(rows), mean(norm.(eachcol(Yva .- m)) ./ yn), vg
end

# One train/test split. Returns DataFrames (empty when test_groups is empty). Writes files into `dir` when dir !== nothing.
function run_split(o, ctx, test_groups; dir=nothing, curve=false, save=true, tag="")
    X, Y, groups, Wn = ctx.X, ctx.Y, ctx.groups, ctx.Wn
    t0 = time(); all_groups = sort(unique(groups)); test_groups = sort(unique(test_groups))
    all(g -> g in all_groups, test_groups) || error("Requested test group is absent from this cache: $test_groups")
    dev = findall(g -> !(g in test_groups), groups); te = findall(g -> g in test_groups, groups)
    isempty(dev) && error("Training split is empty")
    isempty(test_groups) || isempty(te) && error("Test split is empty")
    train_groups = sort(unique(groups[dev]))
    isempty(intersect(train_groups, test_groups)) || error("Train/test group overlap: $(intersect(train_groups, test_groups))")
    for g in vcat(train_groups, test_groups)
        count(==(g), groups) == 31 || error("Group $g must have exactly 31 electrode configurations")
    end
    println("[$tag] train configs: $(length(dev)) ($(length(train_groups)) groups) | test configs: $(length(te)) (groups $test_groups)")
    if curve && dir !== nothing
        cdf, base, vg = loss_curve(ctx, dev, o); CSV.write(joinpath(dir, "loss_curve.csv"), cdf)
        @printf("loss-curve run (val groups %s): final val rel L2 %.2f %% | baseline (mean field) %.1f %%\n", vg, 100cdf.val_rel_l2[end], 100base)
        try
            @eval using Plots
            Base.invokelatest() do
                p = Plots.plot(cdf.epoch, cdf.train_loss; yscale=:log10, label="train loss (scaled coef. MSE)", xlabel="epoch", ylabel="loss", title="loss curve", legend=:topright)
                Plots.plot!(Plots.twinx(p), cdf.epoch, 100 .* cdf.val_rel_l2; color=:red, label="val rel. L2 [%]", ylabel="%")
                Plots.savefig(p, joinpath(dir, "loss_curve.png"))
            end
        catch e
            @warn "plot skipped (CSV was written)" exception = e
        end
    end
    U, m = fit_pca(Y, dev, o["k"]); Ctr = project(U, m, Y, dev)
    F, lo, hi = features(X, dev); Ftr = F[:, dev]
    nets = Vector{Any}(undef, o["seeds"])
    Threads.@threads for sd in 1:o["seeds"]
        nets[sd] = train_mlp(Ftr, Ctr, o, sd); @printf("  [%s] seed %d trained (%.0f s)\n", tag, sd, time() - t0); flush(stdout)
    end
    if save && dir !== nothing
        jldsave(joinpath(dir, "final_model.jld2"); ps=[n.ps for n in nets], sc=[n.s for n in nets], U=U, m=m, lo=lo, hi=hi,
                width=o["width"], depth=o["depth"], skip=o["skip"], k=o["k"], train_groups=train_groups, test_groups=test_groups,
                ensemble_seeds=collect(1:o["seeds"]), activation=uppercase(o["act"]), feature_definition=FEATURE_DEFINITION,
                metric_definitions=METRIC_DEFINITIONS, julia_version=string(VERSION), library_versions=library_versions(),
                cache_identity=ctx.cache_identity, cfg=Dict(k => v for (k, v) in o if k != "test-list"))
    end
    write_run_manifest(dir, ctx, o, train_groups, test_groups; fold=isempty(tag) ? nothing : tag)
    isempty(te) && return (field=DataFrame(), nerve=DataFrame(), point=DataFrame(), cfg=DataFrame(), U=U, m=m)

    Fte = F[:, te]; Yte = Float64.(Y[:, te]); ystd = row_std(Y, dev)
    Cs = [predict_coef(n, Fte) for n in nets]; Cens = mean(Cs)
    rows = NamedTuple[]
    for sd in 1:o["seeds"]
        mt, _ = field_metrics(m .+ U * Cs[sd]', Yte, ystd); push!(rows, merge((model="seed$sd",), mt))
    end
    Yhat = m .+ U * Cens'
    mt, rel2 = field_metrics(Yhat, Yte, ystd); push!(rows, merge((model="ensemble$(o["seeds"])",), mt))
    mp, pca_rel2 = field_metrics(m .+ U * project(U, m, Y, te)', Yte, ystd); push!(rows, merge((model="PCA_floor",), mp))
    mb, baseline_rel2 = field_metrics(repeat(m, 1, length(te)), Yte, ystd); push!(rows, merge((model="BASELINE_mean_field",), mb))

    ex0dev = [j for j in dev if X[10, j] == 0]
    isempty(ex0dev) && error("No ex=0 configurations in the training split for legacy point diagnostic")
    vrange = Dict(nm => begin
        r = real.(nerve_voltage(W, Float64.(Y[:, ex0dev]))[1, :]); maximum(r) - minimum(r)
    end for (nm, W) in Wn)
    nrows = NamedTuple[]; prows = NamedTuple[]
    for (nm, W) in Wn
        Vt = nerve_voltage(W, Yte); Vh = nerve_voltage(W, Yhat)
        for (c, j) in enumerate(te)
            push!(nrows, (nerve=nm, group=groups[j], ex_mm=1000 * X[10, j], rel_l2=norm(Vh[:, c] - Vt[:, c]) / norm(Vt[:, c]),
                          max_abs_err=maximum(abs.(Vh[:, c] - Vt[:, c])), corr=cor(vcat(real.(Vh[:, c]), imag.(Vh[:, c])), vcat(real.(Vt[:, c]), imag.(Vt[:, c])))))
            push!(prows, (nerve=nm, group=groups[j], ex_mm=1000 * X[10, j], pct_of_range=100 * abs(Vh[1, c] - Vt[1, c]) / vrange[nm], v_range=vrange[nm]))
        end
    end
    # extrapolation flag: does a test group's log10 parameter vector leave the training range?
    L = log10.(X[1:9, :]); lo9 = vec(minimum(L[:, dev]; dims=2)); hi9 = vec(maximum(L[:, dev]; dims=2))
    extrap = Dict(g => any((L[:, findfirst(==(g), groups)] .< lo9 .- 1e-9) .| (L[:, findfirst(==(g), groups)] .> hi9 .+ 1e-9)) for g in test_groups)
    cfgdf = DataFrame(group=groups[te], config=te, ex_mm=1000 .* X[10, te], rel_l2=rel2,
                      pca_floor_rel_l2=pca_rel2, baseline_rel_l2=baseline_rel2, extrapolates=[extrap[g] for g in groups[te]],
                      complex_mse_v2=vec(sum(abs2, Yhat .- Yte; dims=1)) ./ N_GRID,
                      complex_mae_v=[mean(hypot.(Yhat[1:N_GRID, c] .- Yte[1:N_GRID, c], Yhat[N_GRID+1:end, c] .- Yte[N_GRID+1:end, c])) for c in 1:length(te)])
    res = (field=DataFrame(rows), nerve=DataFrame(nrows), point=DataFrame(prows), cfg=cfgdf, U=U, m=m)
    if dir !== nothing
        CSV.write(joinpath(dir, "test_metrics.csv"), res.field); CSV.write(joinpath(dir, "nerve_errors_per_config.csv"), res.nerve)
        CSV.write(joinpath(dir, "point_errors_per_config.csv"), res.point); CSV.write(joinpath(dir, "test_per_config.csv"), res.cfg)
    end
    res
end

function report(res, test_groups)
    println("\n", "="^78, "\nHELD-OUT TEST, groups $test_groups (each group scored once)\n", "="^78)
    show(stdout, MIME("text/plain"), res.field[!, [:model, :rel_l2_mean, :rel_l2_median, :rel_l2_p95, :rel_l2_max,
        :real_rel_l2_mean, :imag_rel_l2_mean, :imag_energy_fraction, :complex_mae, :complex_mse, :normalized_mse,
        :median_relative, :p95_relative, :correlation]]); println()
    e = res.field[startswith.(res.field.model, "ensemble"), :]
    if nrow(e) == 1
        @printf("\nHEADLINE (whole field): complex rel L2 mean %.3f %% | median %.3f %% | p95 %.3f %% | max %.3f %%\n", 100e.rel_l2_mean[1], 100e.rel_l2_median[1], 100e.rel_l2_p95[1], 100e.rel_l2_max[1])
        @printf("  real-only mean %.3f %% | imaginary-only mean %.3f %% | imaginary energy %.4f %%\n", 100e.real_rel_l2_mean[1], 100e.imag_rel_l2_mean[1], 100e.imag_energy_fraction[1])
        println("  Interpret the whole-field headline with the component errors above: a low-energy imaginary component can be less accurate without moving the combined result much.")
    end
    println("\nALONG THE NERVE LINES (ensemble; 200 points, trilinear on common grid):")
    for nm in sort(collect(keys(NERVES)))
        s = res.nerve[res.nerve.nerve .== nm, :]
        @printf("  %-8s rel L2 along line: mean %.2f %% | max %.2f %% | max abs err %.2e V | mean corr %.5f\n", nm, 100mean(s.rel_l2), 100maximum(s.rel_l2), maximum(s.max_abs_err), mean(s.corr))
        for g in test_groups
            q = s[s.group .== g, :]; @printf("      group %2d: mean %.2f %% | worst ex %.2f %%\n", g, 100mean(q.rel_l2), 100maximum(q.rel_l2))
        end
    end
    println("\nLEGACY POINT DIAGNOSTIC (not held-out accuracy): |V err| at arc_length 0 as % of the training-split V_real range at ex=0. It is not comparable with complex relative-L2 or old M14 percentages.")
    for nm in sort(collect(keys(NERVES)))
        s = res.point[res.point.nerve .== nm, :]; @printf("  %-8s mean %.3f %% | max %.3f %%\n", nm, mean(s.pct_of_range), maximum(s.pct_of_range))
    end
    println("\nper-group mean relative L2, whole field (ensemble):")
    for g in test_groups
        q = res.cfg[res.cfg.group .== g, :]
        @printf("  group %2d: %.2f %%%s\n", g, 100mean(q.rel_l2), q.extrapolates[1] ? "   [EXTRAPOLATION: parameters outside the training range]" : "")
    end
end

function main(args=ARGS)
    o = options(args); mkpath(o["out-dir"]); t0 = time()
    d = jldopen(o["cache"]); X = Float64.(d["X"]); Y = d["Y"]; groups = d["groups"]; grid = Float64.(d["grid"]); close(d)
    Wn = Dict(k => nerve_operator(grid, v[1], v[2], N_NERVE) for (k, v) in NERVES)
    ctx = (X=X, Y=Y, groups=groups, Wn=Wn, cache_identity=file_identity(o["cache"]))

    if o["cv-folds"] > 0
        order = shuffle(Random.Xoshiro(o["cv-seed"]), sort(unique(groups))); nf = o["cv-folds"]
        folds = [sort(order[i:nf:end]) for i in 1:nf]
        if !isempty(get(o, "folds-file", ""))      # optional: reuse the exact folds of an earlier run (cv_fold_groups.csv: fold,group)
            ff = readlines(o["folds-file"])[2:end]; fg = [parse.(Int, split(l, ",")) for l in ff if !isempty(strip(l))]
            folds = [sort([x[2] for x in fg if x[1] == i]) for i in 1:nf]; @assert sort(vcat(folds...)) == sort(unique(groups))
        end
        println("HOLD OUT EVERY GROUP ONCE: $nf folds: ", folds)
        fold_rows = NamedTuple[]; for (fi, fg) in enumerate(folds), g in fg; push!(fold_rows, (fold=fi, group=g)); end
        CSV.write(joinpath(o["out-dir"], "cv_fold_groups.csv"), DataFrame(fold_rows))
        open(joinpath(o["out-dir"], "cv_protocol.txt"), "w") do io
            println(io, "Cross-validation is group-wise and every group is held out once. Hyperparameters were selected on related cross-validation experiments, so this estimate is not nested and may be mildly optimistic. Use a fully untouched test set for the final unbiased number.")
            println(io, "folds=", folds)
        end
        allcfg = DataFrame[]; allnerve = DataFrame[]; allpoint = DataFrame[]; allfield = DataFrame[]
        for (fi, vg) in enumerate(o["max-folds"] > 0 ? folds[1:o["max-folds"]] : folds)
            fd = joinpath(o["out-dir"], "fold$(fi)"); mkpath(fd)
            res = run_split(o, ctx, vg; dir=fd, curve=false, save=false, tag="fold $fi/$nf")
            push!(allcfg, res.cfg); push!(allnerve, res.nerve); push!(allpoint, res.point)
            push!(allfield, insertcols(res.field[res.field.model .== "ensemble$(o["seeds"])", :], 1, :fold => fi))
            @printf("fold %d/%d done: mean rel L2 %.2f %% (%.0f s)\n", fi, nf, 100mean(res.cfg.rel_l2), time() - t0); flush(stdout)
        end
        cfg = reduce(vcat, allcfg); nv = reduce(vcat, allnerve); pt = reduce(vcat, allpoint)
        CSV.write(joinpath(o["out-dir"], "cv_all_configs.csv"), cfg); CSV.write(joinpath(o["out-dir"], "cv_nerve_configs.csv"), nv)
        CSV.write(joinpath(o["out-dir"], "cv_point_configs.csv"), pt); CSV.write(joinpath(o["out-dir"], "cv_field_per_fold.csv"), reduce(vcat, allfield))
        pg = combine(groupby(cfg, :group), :rel_l2 => mean => :field_rel_l2_mean, :rel_l2 => maximum => :field_rel_l2_max, :extrapolates => first => :extrapolates)
        for nm in ("surface", "deep")
            q = combine(groupby(nv[nv.nerve .== nm, :], :group), :rel_l2 => mean => Symbol("nerve_$(nm)_rel_l2_mean"), :rel_l2 => maximum => Symbol("nerve_$(nm)_rel_l2_max"))
            pg = leftjoin(pg, q; on=:group)
        end
        pp = combine(groupby(pt[pt.nerve .== "surface", :], :group), :pct_of_range => mean => :point_pct_of_range_mean)
        pg = sort(leftjoin(pg, pp; on=:group), :group); CSV.write(joinpath(o["out-dir"], "cv_per_group.csv"), pg)
        println("\n", "="^78, "\nEVERY GROUP HELD OUT ONCE ($nf folds, $(o["seeds"]) seeds per fold)\n", "="^78)
        @printf("whole field rel L2: mean %.2f %% | median %.2f %% | worst group %.2f %% (group %d) | groups above 4 %%: %d of %d\n", 100mean(pg.field_rel_l2_mean),
                100median(pg.field_rel_l2_mean), 100maximum(pg.field_rel_l2_mean), pg.group[argmax(pg.field_rel_l2_mean)], count(>(0.04), pg.field_rel_l2_mean), nrow(pg))
        for nm in ("surface", "deep")
            c = pg[!, Symbol("nerve_$(nm)_rel_l2_mean")]; @printf("nerve %-7s rel L2: mean %.2f %% | worst group %.2f %% (group %d)\n", nm, 100mean(c), 100maximum(c), pg.group[argmax(c)])
        end
        println("groups needing extrapolation: ", pg.group[pg.extrapolates])
        show(stdout, MIME("text/plain"), pg[!, [:group, :field_rel_l2_mean, :field_rel_l2_max, :nerve_surface_rel_l2_mean, :nerve_deep_rel_l2_mean, :extrapolates]]); println()
        @printf("\ntotal %.0f s\n", time() - t0)
    else
        res = run_split(o, ctx, o["test-list"]; dir=o["out-dir"], curve=o["curve"] == 1, save=true, tag="split")
        isempty(o["test-list"]) ? println("trained on all groups; model saved to $(o["out-dir"])/final_model.jld2") : report(res, o["test-list"])
        @printf("\ntotal %.0f s\n", time() - t0)
    end
end

# Predict complex fields (Re;Im stacked, length 2*N_GRID) for new parameter sets (9 x n: Ts Tf Tm sigma_skin sigma_fat
# sigma_muscle_par sigma_muscle_perp eps_fat eps_skin; SI units, as in the dataset) at electrode positions ex (length n, metres).
function predict_fields(model_file, params9, ex)
    d = JLD2.load(model_file); X = vcat(Float64.(params9), reshape(Float64.(ex), 1, :))
    F, _, _ = features(X, nothing; lo=d["lo"], hi=d["hi"])
    model = build_mlp(10, d["k"], d["width"], d["depth"]; skip=get(d, "skip", 0) == 1); _, st = Lux.setup(Random.Xoshiro(0), model)
    C = mean([Float64.(first(Lux.apply(model, Float32.(F), d["ps"][i], st))') .* d["sc"][i] for i in eachindex(d["ps"])])
    d["m"] .+ d["U"] * C'
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
