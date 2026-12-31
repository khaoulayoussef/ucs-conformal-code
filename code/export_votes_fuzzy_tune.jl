# export_votes_fuzzy_tune.jl  (same as export_votes_fuzzy.jl, but N, nu, theta_GA, chi, mu and tau are read from the jobs file tune_jobs.csv, one set per run)
# Original header follows.
# export_votes_fuzzy.jl
# Trains Fuzzy-UCS (jUCS, Shiraishi et al.) on the training file of each run and writes the CLASS VOTES of every
# calibration case and every test case, so that the conformal step can be done in Python.
#
# Where to put it: in the jUCS folder, next to Project.toml (it reads the files of that folder, it changes none of them).
# How to run (from the jUCS folder):
#   julia --project=. export_votes_fuzzy.jl --jobs <fuzzy_jobs.csv> --outdir <folder> --inference vote
#   julia --project=. export_votes_fuzzy.jl --jobs <fuzzy_jobs.csv> --outdir <folder> --inference ds
# fuzzy_jobs.csv is written by `python fuzzy_lcs_test.py prepare ...`; one votes file per run is written in --outdir.
# A run whose votes file already exists is skipped, so the script can be stopped and started again.
#
# What it reuses from jUCS, unchanged: Environment, normalize_columns (min-max with the TRAINING minimum and maximum, clipped to [0,1]),
# FUCS, run_experiment, generate_match_set, generate_BetP_set.  What it adds: it returns the vote vector that the original code computes and then throws away.
#   vote : sum over the experienced matching rules of  fitness * matching degree * numerosity, in the class of the rule  (voting_based_inference of jUCS)
#   ds   : pignistic probability BetP of the Dempster-Shafer scheme  (Dempster_Shafer_theory_based_inference of jUCS)
using ArgParse, Random, CSV, DataFrames, Printf

include(joinpath(@__DIR__, "environment", "real_world.jl"))
include(joinpath(@__DIR__, "fuzzy-ucs", "fparameters.jl"))
include(joinpath(@__DIR__, "fuzzy-ucs", "fhelper.jl"))
include(joinpath(@__DIR__, "fuzzy-ucs", "fucs.jl"))

function parse_cli()
    s = ArgParseSettings(description="Train Fuzzy-UCS and write the class votes of the calibration and test cases")
    @add_arg_table s begin
        "--jobs"
            help = "CSV listing the runs: name,train,cal,test,iters,P_hash,seed"
            arg_type = String
            required = true
        "--outdir"
            help = "Folder where one votes file per run is written"
            arg_type = String
            required = true
        "--inference", "-i"
            help = "Class inference: vote or ds"
            arg_type = String
            default = "vote"
        "-N"
            help = "Maximum number of rules (500 = the value used for UCS and XCS in the paper)"
            arg_type = Int64
            default = 500
    end
    return parse_args(s)
end

const Cell = Union{Float64, Int64, String}

# CSV without header, last column = class (integer from 0), "?" = missing value
function read_matrix(path::String)::Array{Cell, 2}
    df = CSV.read(path, DataFrame; header=false)
    n, d = nrow(df), ncol(df)
    m = Array{Cell}(undef, n, d)
    for i in 1:n, j in 1:d
        x = df[i, j]
        if j == d
            m[i, j] = Int64(round(Float64(x)))
        elseif ismissing(x)
            m[i, j] = "?"
        elseif x isa AbstractString
            m[i, j] = String(x)
        else
            m[i, j] = Float64(x)
        end
    end
    return m
end

# the class votes of one case, as the original inference functions compute them (but not reduced to the winning class)
function class_votes(fucs::FUCS, state::Vector{Cell}, inference::String)
    match_set = generate_match_set(fucs, state, -1, true)
    experienced = filter(clas -> clas.experience > fucs.parameters.theta_exploit, match_set)
    if inference == "vote"
        votes = zeros(fucs.env.num_actions)
        for clas in experienced
            votes[argmax(clas.weight_array)] += clas.fitness * clas.matching_degree * clas.numerosity
        end
        return votes, length(experienced)
    elseif inference == "ds"
        return generate_BetP_set(fucs, match_set), length(experienced)
    else
        error("--inference must be vote or ds")
    end
end

function run_job(job, args)
    name = String(job.name)
    out = joinpath(args["outdir"], name * ".csv")
    if isfile(out)
        println("skip ", name, " (votes file exists)")
        return
    end
    t0 = time()
    seed = Int64(job.seed)
    tr = read_matrix(String(job.train)); ca = read_matrix(String(job.cal)); te = read_matrix(String(job.test))
    d = size(tr, 2)
    @assert size(ca, 2) == d && size(te, 2) == d "train, cal and test files must have the same number of columns"
    labels = Int64.(vcat(tr[:, d], ca[:, d], te[:, d]))
    @assert minimum(labels) >= 0 "class labels must be integers starting at 0"
    K = maximum(labels) + 1

    # same normalisation as jUCS: minimum and maximum of the TRAINING file, applied to the calibration and test cases, clipped to [0,1]
    rest = vcat(ca, te)
    trn, restn = normalize_columns(tr, rest)
    nca = size(ca, 1)
    calN = restn[1:nca, :]
    teN = restn[(nca + 1):end, :]
    env = Environment(seed, false, K, d - 1, 0, trn, restn, vcat(trn, restn), String(job.train), Vector(1:size(trn, 1)))

    P = Dict{String, Any}("N" => Int64(job.N), "F0" => 0.99, "nu" => Float64(job.nu), "theta_GA" => Int64(job.theta_GA), "chi" => Float64(job.chi), "mu" => Float64(job.mu),
                          "theta_del" => 50, "delta" => 0.1, "theta_sub" => 50, "tau" => Float64(job.tau),
                          "do_GA_subsumption" => true, "do_correct_set_subsumption" => true,
                          "P_hash" => Float64(job.P_hash), "theta_exploit" => 10.0)
    fucs = FUCS(env, Parameters(P))
    Random.seed!(seed)
    iters = Int64(job.iters) > 0 ? Int64(job.iters) : 50 * size(trn, 1)
    env.is_exploit = false
    for _ in 1:iters
        run_experiment(fucs)
    end
    env.is_exploit = true

    mkpath(args["outdir"])
    tmp = out * ".tmp"
    n_ok = 0; n_zero = 0; n_all = 0
    open(tmp, "w") do io
        println(io, join(vcat(["split", "row", "label", "n_exp"], ["v$(k)" for k in 0:(K - 1)]), ","))
        for (tag, data) in (("cal", calN), ("test", teN))
            for i in 1:size(data, 1)
                state = data[i, 1:(size(data, 2) - 1)]
                votes, nexp = class_votes(fucs, state, args["inference"])
                label = Int64(data[i, size(data, 2)])
                println(io, tag, ",", i, ",", label, ",", nexp, ",", join((@sprintf("%.12g", x) for x in votes), ","))
                if tag == "test"
                    n_all += 1
                    if sum(votes) <= 0
                        n_zero += 1
                    elseif argmax(votes) - 1 == label
                        n_ok += 1
                    end
                end
            end
        end
    end
    mv(tmp, out; force=true)
    @printf("%-40s rules=%4d  test accuracy=%.3f  test cases without any experienced matching rule=%.3f  %.0fs\n",
            name, length(fucs.population), n_ok / max(n_all, 1), n_zero / max(n_all, 1), time() - t0)
end

args = parse_cli()
jobs = CSV.read(args["jobs"], DataFrame)
println(nrow(jobs), " runs, inference = ", args["inference"], ", N = ", args["N"])
for job in eachrow(jobs)
    try
        run_job(job, args)
    catch err
        println("!! ", job.name, " failed: ", sprint(showerror, err))
    end
end
println("done")
