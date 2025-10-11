using LogisticSAEM
using Test
using GLM
using Statistics
using Random
using Distributions
using LinearAlgebra

# --- Test Data Generation ---
# We'll create a synthetic dataset where we know the true parameters.
# This helps in verifying that the model estimates are reasonable.
function generate_test_data(n, p; missing_fraction=0.2, seed=42)
    rng = MersenneTwister(seed)
    
    # True parameters for data generation
    true_mu = randn(rng, p)
    L = randn(rng, p, p)
    true_sigma = L * L' + I
    true_beta_features = randn(rng, p) * 2
    true_intercept = 0.5
    true_beta = vcat(true_intercept, true_beta_features)

    # Generate complete data
    X = rand(rng, MvNormal(true_mu, true_sigma), n)'
    X_design = hcat(ones(n), X)
    linear_pred = X_design * true_beta
    probs = 1.0 ./ (1.0 .+ exp.(-linear_pred))
    y = rand(rng, n) .< probs
    
    # Introduce missing values (MCAR)
    X_missing = copy(X)
    n_elements = n * p
    n_missing = round(Int, n_elements * missing_fraction)
    missing_indices = sample(rng, 1:n_elements, n_missing, replace=false)
    X_missing[missing_indices] .= NaN
    
    return X, y, X_missing, true_beta, true_mu, true_sigma
end

function calculate_auc(y_true::AbstractVector, y_scores::AbstractVector)
    y_true_bool = Bool.(y_true)
    
    scores_pos = y_scores[y_true_bool]
    scores_neg = y_scores[.!y_true_bool]

    num_pos = length(scores_pos)
    num_neg = length(scores_neg)

    if num_pos == 0 || num_neg == 0
        return 0.5
    end

    comparison_sum = 0.0
    for s_pos in scores_pos
        for s_neg in scores_neg
            if s_pos > s_neg
                comparison_sum += 1.0
            elseif s_pos == s_neg
                comparison_sum += 0.5
            end
        end
    end

    return comparison_sum / (num_pos * num_neg)
end



@testset "LogisticSAEM.jl" begin

    # Generate data once for all tests
    n, p = 600, 5
    X_complete, y, X_missing, true_beta, true_mu, true_sigma = generate_test_data(n, p)

    # --- Test Suite 1: Constructor and Input Validation ---
    @testset "Constructor and Input Validation" begin
        # Default constructor
        model = SAEMLogisticRegression()
        @test model.maxruns == 500
        @test model.tol_em == 1e-7

        # Keyword arguments
        model_custom = SAEMLogisticRegression(maxruns=100, tol_em=1e-5)
        @test model_custom.maxruns == 100
        @test model_custom.tol_em == 1e-5
        
        # Test validation errors in constructor
        @test_throws ArgumentError SAEMLogisticRegression(maxruns=-1)
        @test_throws ArgumentError SAEMLogisticRegression(tol_em=0.0)
        @test_throws ArgumentError SAEMLogisticRegression(nmcmc=0)
    end

    # --- Test Suite 2: `check_X_y` internal function ---
    @testset "check_X_y Validation" begin
        # Error for non-binary y
        y_non_binary = rand(n)
        @test_throws ArgumentError LogisticSAEM.check_X_y(X_complete, y_non_binary)

        # Error for missing values in y
        y_with_missing = Vector{Union{Bool, Missing}}(y)
        y_with_missing[1] = missing
        @test_throws ArgumentError LogisticSAEM.check_X_y(X_complete, y_with_missing)

        # Error for column with all NaNs
        X_bad_col = copy(X_complete)
        X_bad_col[:, 1] .= NaN
        @test_throws ArgumentError LogisticSAEM.check_X_y(X_bad_col, y)

        # Warning for row with all NaNs
        X_bad_row = copy(X_complete)
        X_bad_row[1, :] .= NaN
        X_out, y_out = @test_logs (:warn, r"rows with all NaN values in X have been removed") LogisticSAEM.check_X_y(X_bad_row, y)
        @test size(X_out, 1) == n - 1
        @test length(y_out) == n - 1
    end

    # --- Test Suite 3: Fit on Complete Data ---
    @testset "Fit on Complete Data (should match GLM)" begin
        # Fit with LogisticSAEM
        model_complete = SAEMLogisticRegression(random_state=42, var_cal=true, ll_obs_cal=true)
        LogisticSAEM.fit!(model_complete, X_complete, y)

        # Fit with standard GLM for comparison
        glm_model = glm(hcat(ones(n), X_complete), y, Binomial(), LogitLink())
        glm_coefs = coef(glm_model)
        glm_stderrs = stderror(glm_model)

        # The model should report convergence in 0 iterations
        @test model_complete.converged
        @test model_complete.n_iterations == 0
        
        # Coefficients should be very close to GLM's results
        LogisticSAEM_coefs = vcat(model_complete.intercept, model_complete.coef)
        @test isapprox(LogisticSAEM_coefs, glm_coefs, atol=1e-6)

        # Standard errors should also be very close
        @test isapprox(model_complete.std_err, glm_stderrs, atol=1e-5)
        
        # Estimated mu and sigma should match sample statistics
        @test isapprox(model_complete.mu, mean(X_complete, dims=1)', atol=1e-6)
    end

    # --- Test Suite 4: Fit on Data with Missing Values ---
    @testset "Fit on Data with Missing Values" begin
        model_missing = SAEMLogisticRegression(random_state=42, maxruns=2000, var_cal=true, ll_obs_cal=true)
        LogisticSAEM.fit!(model_missing, X_missing, y)

        # Algorithm should converge
        @test model_missing.converged
        @test model_missing.n_iterations > 0
        
        # Coefficients and standard errors should be finite numbers
        @test all(isfinite, model_missing.coef)
        @test all(x -> isfinite(x) && x >= 0, model_missing.std_err)

        # The estimated mu should be reasonably close to the true mu
        @test isapprox(model_missing.mu, true_mu, atol=0.5) # Looser tolerance due to missingness

        # The observed log-likelihood should be a finite number
        @test isfinite(model_missing.ll_obs)
    end
    
    # --- Test Suite 5: Reproducibility ---
    @testset "Reproducibility with random_state" begin
        model1 = SAEMLogisticRegression(random_state=123, maxruns=50)
        LogisticSAEM.fit!(model1, X_missing, y, progress_bar=false)

        model2 = SAEMLogisticRegression(random_state=123, maxruns=50)
        LogisticSAEM.fit!(model2, X_missing, y, progress_bar=false)

        # All key results should be identical
        @test model1.coef == model2.coef
        @test model1.intercept == model2.intercept
        @test model1.mu == model2.mu
        @test model1.sigma == model2.sigma
    end

    # --- Test Suite 6: Prediction Functions ---
    @testset "Prediction Functions" begin
        # First, fit a model to use for predictions
        model = SAEMLogisticRegression(random_state=42, maxruns=100)
        LogisticSAEM.fit!(model, X_missing, y, progress_bar=false)
        
        # Create some new test data
        X_test_complete, _, X_test_missing, _, _, _ = generate_test_data(50, p, seed=101)

        count_nan_per_row = sum(isnan.(X_test_missing), dims=2)
        rows_at_least_one_observed = findall(x -> x < p, count_nan_per_row)
        
        # Test predict_proba on data with missing values
        probs = LogisticSAEM.predict_proba(model, X_test_missing, method=:map)
        @test size(probs) == (length(rows_at_least_one_observed), 2)
        @test all(0 .<= probs .<= 1)
        @test all(isapprox.(sum(probs, dims=2), 1.0))

        # Test predict on data with missing values
        preds = LogisticSAEM.predict(model, X_test_missing)
        @test length(preds) == length(rows_at_least_one_observed)
        @test all(p -> p in (0, 1), preds)
        
        # Test prediction on complete data (should be faster)
        probs_complete = LogisticSAEM.predict_proba(model, X_test_complete)
        @test size(probs_complete) == (50, 2)
        @test all(isapprox.(sum(probs_complete, dims=2), 1.0))
    end

    @testset "Model Performance (AUC)" begin

        X, y, X_missing, true_beta, true_mu, true_sigma = generate_test_data(1000, 5, missing_fraction=0.3, seed=202)
        X_train = X[1:800, :]
        y_train = y[1:800]
        X_test = X[801:end, :]
        y_test = y[801:end]
        X_missing_train = X_missing[1:800, :]
        X_missing_test = X_missing[801:end, :]

        model_for_auc = SAEMLogisticRegression(random_state=42, maxruns=300)
        LogisticSAEM.fit!(model_for_auc, X_missing_train, y_train, progress_bar=false)

        # 3. Get the predicted probabilities for the positive class (class 1).
        probs = LogisticSAEM.predict_proba(model_for_auc, X_missing_test)
        scores = probs[:, 2] # We only need the scores for the positive class.

        # 4. Calculate the Area Under the ROC Curve (AUC).
        @test length(scores) == length(y_test)
        @test all(0 .<= scores .<= 1)
        @test all(isa.(y_test, Bool))
        auc_value = calculate_auc(y_test, scores)

        # 5. Assert that the AUC is reasonably high.
        @test auc_value > 0.65
        println("AUC on test set: ", round(auc_value, digits=3))
    end

end