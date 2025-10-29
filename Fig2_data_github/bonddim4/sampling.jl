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
seednum = 1359
Random.seed!(seednum)

const eN = 2
const Nsample = 10^eN
const χ = 4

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
            verbose=0, 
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
            Optim.Options(x_reltol = opt_params["x_reltol"], 
                f_abstol = opt_params["f_abstol"], 
                iterations = opt_params["iterations"], 
                show_trace = opt_params["show_trace"], 
                show_every = opt_params["show_every"]
                )
            )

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
    ψc = @suppress ITensorInfiniteMPS.mixed_canonical(ψ, tol=1e-10)
    C = ψc.C[1]
    Ũ, S, Ṽ = svd(C, inds(C)[1])
    return Vector(diag(S))
end

mutable struct bondDMRGObserver <: AbstractObserver
    energy_tol::Float64
    last_energy::ComplexF64
    bondDMRGObserver(energy_tol=0.0) = new(energy_tol,10000.0)
end

function ITensorMPS.checkdone!(o::bondDMRGObserver; kwargs...)
    sw = kwargs[:sweep]
    energy = kwargs[:energy]
    if abs(energy-o.last_energy)/abs(energy) < o.energy_tol
      return true
    end
    # Otherwise, update last_energy and keep going
    o.last_energy = energy
    return false
end

function ITensorMPS.measure!(o::bondDMRGObserver; kwargs...)
    energy = kwargs[:energy]
    sweep = kwargs[:sweep]
    bond = kwargs[:bond]
    outputlevel = kwargs[:outputlevel]
end

function construct_MPO(sites::Vector{Index{Int64}}, A0::Matrix{ComplexF64}, A1::Matrix{ComplexF64})
    N = length(sites)
    H1 = +(repeat([MPO(ComplexF64, sites, "Id")], 4)...; alg=directsum)
    A0dag, A1dag = conj(A0), conj(A1)
    # construct H1
    for i in 1:N
        H1[i] = 0*H1[i]
    end
    ## site 1
    H1[1][:,:,1] = A1
    H1[1][:,:,2] = A0
    ## site 2
    H1[2][:,:,1,1] = A1dag
    H1[2][:,:,2,2] = A0dag
    ## site 3
    H1[3][:,:,1,1] = A0
    H1[3][:,:,1,2] = A1
    H1[3][:,:,2,3] = A1
    H1[3][:,:,2,4] = A0
    ## site 4
    H1[4][:,:,1,1] = A0dag
    H1[4][:,:,2,2] = A1dag
    H1[4][:,:,3,1] = A1dag
    H1[4][:,:,4,2] = A0dag
    ## site 5
    H1[5][:,:,1,1] = A0
    H1[5][:,:,1,2] = A1
    H1[5][:,:,2,3] = A1
    H1[5][:,:,2,4] = A0
    ## site 6
    H1[6][:,:,1,1] = A0dag
    H1[6][:,:,2,2] = A1dag
    H1[6][:,:,3,1] = A1dag
    H1[6][:,:,4,2] = A0dag
    ## site 7
    H1[7][:,:,1,1] = A1
    H1[7][:,:,2,2] = A0
    ## site 8
    H1[8][:,:,1] = A1dag
    H1[8][:,:,2] = A0dag
    # reduce bond dimension
    truncate!(H1; cutoff=1e-12)

    H2 = +(repeat([MPO(ComplexF64, sites, "Id")], 4)...; alg=directsum)
    for i in 1:N
        H2[i] = 0*H2[i]
    end
    # construct H2
    ## site 1
    H2[1][:,:,1] = A1
    H2[1][:,:,2] = A0
    ## site 2
    H2[2][:,:,1,1] = A0dag
    H2[2][:,:,2,2] = A1dag
    ## site 3
    H2[3][:,:,1,1] = A0
    H2[3][:,:,1,2] = A1
    H2[3][:,:,2,3] = A1
    H2[3][:,:,2,4] = A0
    ## site 4
    H2[4][:,:,1,1] = A1dag
    H2[4][:,:,2,2] = A0dag
    H2[4][:,:,3,1] = A0dag
    H2[4][:,:,4,2] = A1dag
    ## site 5
    H2[5][:,:,1,1] = A0
    H2[5][:,:,1,2] = A1
    H2[5][:,:,2,3] = A1
    H2[5][:,:,2,4] = A0
    ## site 6
    H2[6][:,:,1,1] = A1dag
    H2[6][:,:,2,2] = A0dag
    H2[6][:,:,3,1] = A0dag
    H2[6][:,:,4,2] = A1dag
    ## site 7
    H2[7][:,:,1,1] = A1
    H2[7][:,:,2,2] = A0
    ## site 8
    H2[8][:,:,1] = A0dag
    H2[8][:,:,2] = A1dag
    # reduce bond dimension
    truncate!(H2; cutoff=1e-12)
    return H1, H2
end

function sre2_density_dmrg(A0::Matrix{ComplexF64}, A1::Matrix{ComplexF64})::Float64
    sites = siteinds("Qudit", 8; dim=χ)
    H1, H2 = construct_MPO(sites, A0, A1)
    H1 = -H1
    H2 = -H2
    nsweeps = 100
    maxdim = [16, 32, 64, 128, 256]
    cutoff = [1E-9]
    psi0 = random_mps(sites; linkdims=8)
    obs = bondDMRGObserver(1e-9)
    energy, psi = dmrg([H1, H2], psi0; nsweeps, maxdim, cutoff, outputlevel=0, ishermitian=false, observer=obs)
    GC.gc()
    m2 = -log(abs(energy/2)) - log(2)
    return m2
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
        return sre2_density_dmrg(Ap0, Ap1)
    end
    bo_params = Dict(
        "lower_bounds" => [0, 0, 0], 
        "upper_bounds" => [π/2, 2π, 2π], 
        "n_iter" => 80, 
        "init_points" => 45, 
    )

    opt_params = Dict(
        "algorithm" => NelderMead(), 
        "x_reltol" => 1e-7, 
        "f_abstol" => 1e-7, 
        "iterations" => 120,
        "show_trace" => true, 
        "show_every" => 1, 
    )

    fmin = co_opt.combined_minimize(UA_sre, false, bo_params, opt_params)
    return fmin
end

let
    magic_lst = repeat([0., ], Nsample)
    mmlst = repeat([0., ], Nsample)
    EE_spec_lst = repeat([[0., 0., 0., 0.], ], Nsample)
    snum = 0
    t0 = now()
    while snum < Nsample
        t_point = now()
        snum += 1
        try
            A0 = cis.(2π .* rand(Float64, χ, χ)) .* rand(Float64, χ, χ)
            A1 = cis.(2π .* rand(Float64, χ, χ)) .* rand(Float64, χ, χ)
            T = kron(A0, conj(A0)) + kron(A1, conj(A1))
            vals, vecs, info = eigsolve(T, 1, :LM; tol=1e-14)
            A0 = A0/sqrt(vals[1])
            A1 = A1/sqrt(vals[1])
            ee_spec = entanglement_spectrum(A0, A1)
            # DMRG routine
            m2 = sre2_density_dmrg(A0, A1)
            magic_lst[snum] = m2
            EE_spec_lst[snum] = ee_spec
            # minimized SRE, non-local magic_lst
            println(f"un-minimized m2: {m2}")
            mmlst[snum] = minimize_sre_density(A0, A1)
        catch error
            m2, ee_spec = 0., 0.
            snum -= 1
            println("An error happen! ")
            @show error
        end

        t1 = now()
        x = snum/Nsample
        ttf = Dates.Millisecond(round(Int64, ((1-x)/x)*Dates.value(t1-t0)))
        println(f"Now at {100*x:.2f}%, time cost: {canonicalize(t1-t_point)}")
        println(f"time from start: {canonicalize(t1-t0)}, time to finish: {canonicalize(ttf)}")
    end

    np.save(f"CF64_bond{χ}_log10N{eN}_seed{seednum}_mlst_mmlst", np.array([magic_lst,mmlst]))
    np.save(f"CF64_bond{χ}_log10N{eN}_seed{seednum}_eespec", np.array(EE_spec_lst))

end