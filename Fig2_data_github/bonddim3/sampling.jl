ENV["OMP_NUM_THREADS"] = "1" # export OMP_NUM_THREADS=1
ENV["OPENBLAS_NUM_THREADS"] = "1" # export OPENBLAS_NUM_THREADS=1
ENV["MKL_NUM_THREADS"] = "1" # export MKL_NUM_THREADS=1
ENV["VECLIB_MAXIMUM_THREADS"] = "1" # export VECLIB_MAXIMUM_THREADS=1
ENV["NUMEXPR_NUM_THREADS"] = "1" # export NUMEXPR_NUM_THREADS=1
using LinearAlgebra
BLAS.set_num_threads(2)
using Random
using KrylovKit
using PyCall
using ProgressBars
using PyFormattedStrings
using Suppressor
using ITensors, ITensorMPS, ITensorInfiniteMPS
using Dates
using Optim
np = pyimport("numpy")
seednum = 1804
Random.seed!(seednum)

const eN = 2
const Nsample = 10^eN
const χ = 3

module co_opt
    using PyCall
    using Optim
    using PyFormattedStrings

    py"""
    from bayes_opt import BayesianOptimization

    def bo_minimize(f, lower_bounds, upper_bounds, n_iter, init_points):
        def ftbo(x0, x1, x2): return -f([x0, x1, x2])
        optimizer = BayesianOptimization(
            f=ftbo,
            pbounds={'x0':(lower_bounds[0],upper_bounds[0]), 
                    'x1':(lower_bounds[1],upper_bounds[1]), 
                    'x2':(lower_bounds[2],upper_bounds[2])},
            verbose=2, 
            random_state=1,
        )
        optimizer.maximize(init_points=init_points, n_iter=n_iter)
        minimum = -optimizer.max['target']
        x0 = optimizer.max['params']['x0']
        x1 = optimizer.max['params']['x1']
        x2 = optimizer.max['params']['x2']
        return minimum, [x0, x1, x2]

    """

    function combined_minimize(f, summary, bo_params, opt_params)
        # bayesian optimization
        bo_minimum, bo_vec_x = py"bo_minimize"(f, 
            bo_params["lower_bounds"], bo_params["upper_bounds"], 
            bo_params["n_iter"], bo_params["init_points"])
        # ordinary optimization
        res = optimize(f, bo_vec_x, opt_params["algorithm"], 
            Optim.Options(x_reltol = opt_params["x_reltol"], f_abstol = opt_params["f_abstol"], 
                show_trace=opt_params["show_trace"], show_every=opt_params["show_every"]))

        if summary
            println(f"BO result: fmin = {bo_minimum}, x = {bo_vec_x}")
            println(f"ordinary optimization result: fmin = {minimum(res)}, x = {Optim.minimizer(res)}")
        end

        return minimum(res)
    end
end


function entanglement_spectrum(A0::Matrix{ComplexF64}, A1::Matrix{ComplexF64})::Vector{Float64}
    A = permutedims(cat(A0, A1; dims=3), (1, 3, 2))
    sites = siteinds("Qubit", 2)
    ψ = InfiniteMPS(ComplexF64, sites; space=χ)
    l, s, r = inds(ψ[1])
    ψ[1] = ITensor(A, l, s, r)
    l, s, r = inds(ψ[2])
    ψ[2] = ITensor(A, l, s, r)
    ψc = @suppress ITensorInfiniteMPS.mixed_canonical(ψ, tol=1e-11) 
    C = ψc.C[1]
    Ũ, S, Ṽ = svd(C, inds(C)[1])
    return Vector(diag(S))
end

function sre2_density(A0::Matrix{ComplexF64}, A1::Matrix{ComplexF64})::Float64
    E0 = (kron(A0, conj(A0)) + kron(A1, conj(A1)))/sqrt(2)
    E1 = (kron(A0, conj(A1)) + kron(A1, conj(A0)))/sqrt(2)
    E2 = (kron(A0, conj(A1)) - kron(A1, conj(A0)))/sqrt(2)
    E3 = (kron(A0, conj(A0)) - kron(A1, conj(A1)))/sqrt(2)
    D = kron(E0, E0, E0, E0) + kron(E1, E1, E1, E1) + kron(E2, E2, E2, E2) + kron(E3, E3, E3, E3)
    vals, vecs, info = eigsolve(D, 1, :LM; tol=1e-12)
    return -log(abs(vals[1])) - log(2)
end

urand(a::Float64, b::Float64)::Float64 = a+(b-a)*rand()
urand(b::Float64)::Float64 = urand(0, b)

function U(θ::Float64, λ::Float64, μ::Float64)::Matrix{ComplexF64}
    return [exp(1im*λ)*cos(θ) exp(1im*μ)*sin(θ); -exp(-1im*μ)*sin(θ) exp(-1im*λ)*cos(θ)]
end

function minimize_sre_density(A0::Matrix{ComplexF64}, A1::Matrix{ComplexF64})::Float64
    function UA_sre(x)::Float64
        Umat = U(x[1], x[2], x[3])
        Ap0 = Umat[1,1]*A0 + Umat[1,2]*A1
        Ap1 = Umat[2,1]*A0 + Umat[2,2]*A1
        return sre2_density(Ap0, Ap1)
    end
    bo_params = Dict(
        "lower_bounds" => [0, 0, 0], 
        "upper_bounds" => [π/2, 2π, 2π], 
        "n_iter" => 80, 
        "init_points" => 20, 
    )

    opt_params = Dict(
        "algorithm" => NelderMead(), 
        "x_reltol" => 1e-9, 
        "f_abstol" => 1e-9, 
        "show_trace" => true, 
        "show_every" => 1, 
    )

    fmin = co_opt.combined_minimize(UA_sre, false, bo_params, opt_params)
    return fmin
end


let 
    magic_lst = repeat([0.,], Nsample)
    mini_m2lst = repeat([0.,], Nsample)
    EE_spec_lst = repeat([repeat([0.], χ), ], Nsample)
    work_done = 0
    for i in 1:Nsample
        t0 = now()
        # randomly generate A^s tensor
        A0 = cis.(2π .* rand(Float64, χ, χ)) .* rand(Float64, χ, χ)
        A1 = cis.(2π .* rand(Float64, χ, χ)) .* rand(Float64, χ, χ)
        T = kron(A0, conj(A0)) + kron(A1, conj(A1))
        vals, vecs, info = eigsolve(T, 1, :LM; tol=1e-13)
        A0 = A0/sqrt(vals[1])
        A1 = A1/sqrt(vals[1])
        # un-minimized SRE, and entanglement spectrum
        m2, ee_spec = sre2_density(A0, A1), entanglement_spectrum(A0, A1)
        magic_lst[i] = m2
        EE_spec_lst[i] = ee_spec
        # minimized SRE, non-local magic_lst
        println(f"un-minimized m2: {m2}")
        mini_m2lst[i] = minimize_sre_density(A0, A1)
        t1 = now()
        work_done += 1
        println(f"{work_done/Nsample*100:.2f}% done, time: {canonicalize(t1-t0)}")
    end

    np.save(f"CF64_bond{χ}_log10N{eN}_seed{seednum}_mlst", np.array([magic_lst, mini_m2lst]))
    np.save(f"CF64_bond{χ}_log10N{eN}_seed{seednum}_eespec", np.array(EE_spec_lst))
end

