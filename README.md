# LogisticSAEM.jl

[![Build Status](https://github.com/ChristopheMuller/LogisticSAEM.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/ChristopheMuller/LogisticSAEM.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![](https://img.shields.io/badge/version-v1.0.2-blue)](https://github.com/ChristopheMuller/LogisticSAEM.jl/releases)
[![](https://img.shields.io/badge/license-MIT-green)](LICENSE)


A Julia package for fitting logistic regression models in the presence of missing covariate data using the **Stochastic Approximation Expectation-Maximization (SAEM)** algorithm.

It is a direct port of the `misaem` R and python packages available on CRAN and PyPI, respectively.

## Problem Statement

Standard logistic regression implementations, such as `GLM.jl`, require a complete dataset. They cannot handle observations where some of the covariates (features) are missing. This package provides a robust solution for binary classification tasks on datasets with missing values.

The core assumption of the model is that the covariates follow a **multivariate normal distribution**. The SAEM algorithm is then used to perform efficient maximum likelihood estimation of the logistic regression coefficients, as well as the mean and covariance of the feature distribution.

## Features
* Handles missing data (NaN) in covariates for logistic regression.

* Implements the SAEM algorithm for robust parameter estimation.

* Assumes covariates follow a multivariate normal distribution and estimates its parameters (mu and sigma).

* Provides methods for prediction (predict, predict_proba) on new data, even if it contains missing values.

* Calculates standard errors for coefficients using Louis' method.

* Follows the familiar fit! and predict API pattern common in machine learning packages.

## Citation
This package is based on the SAEM algorithm for logistic regression with missing covariates. For more details on the methodology, please refer to the following publication:

Jiang, W., Josse, J., Lavielle, M., & TraumaBase Group. (2020). Logistic regression with missing covariates—Parameter estimation, model selection and prediction within a joint-modeling framework. Computational Statistics & Data Analysis, 145, 106907.

## Contributing

We welcome contributions! If you encounter any bugs, have feature requests, or want to contribute to the code, please open an issue or a pull request on our [GitHub repository](https://github.com/ChristopheMuller/LogisticSAEM.jl).

## Example
Here is a basic example of how to use LogisticSAEM.jl on a synthetic dataset with missing values.


```julia
using LogisticSAEM
using Random
using Distributions
using LinearAlgebra
using Printf

# 1. Generate Synthetic Data
Random.seed!(42)
n_samples = 1000
n_features = 5

# Define true parameters for the simulation
true_intercept = 0.5
true_coefs = randn(n_features) * 1.5

# Covariates are drawn from a multivariate normal distribution
X_complete = rand(MvNormal(zeros(n_features), I), n_samples)'

# The binary response `y` is generated based on the logistic model
linear_pred = X_complete * true_coefs .+ true_intercept
probabilities = 1.0 ./ (1.0 .+ exp.(-linear_pred))
y = rand.(Bernoulli.(probabilities))

# 2. Introduce Missing Values (NaNs) into the Covariates
X_missing = copy(X_complete)
prop_na = 0.3 # 30% of values will be missing
missing_mask = rand(n_samples, n_features) .< prop_na
X_missing[missing_mask] .= NaN

# 3. Initialize and Fit the SAEM Model
model = LogisticSAEM.SAEMLogisticRegression(
    random_state = 123,
    maxruns = 300, # Number of SAEM iterations
    var_cal = true # Calculate standard errors for coefficients
)

println("Fitting the SAEM model...")
LogisticSAEM.fit!(model, X_missing, y)
println("... fitting complete.")

# 4. Inspect the Results
println("\n" * "="^50)
println("MODEL RESULTS")
println("="^50)
println("Algorithm converged: ", model.converged, " in ", model.n_iterations, " iterations.")
println("\nTrue Intercept:     ", round(true_intercept, digits=3))
println("Estimated Intercept:  ", round(model.intercept, digits=3))

println("\nComparison of True vs. Estimated Coefficients:")
println("-------------------------------------------------")
println(" Index |   True   | Estimated | Std. Error")
println("-------------------------------------------------")
for i in 1:n_features
    @printf(" %-5d | %8.3f | %9.3f | %10.3f\n",
            i, true_coefs[i], model.coef[i], model.std_err[i+1])
end
println("-------------------------------------------------")

# 5. Predict on New Data with Missing Values
println("\nMaking predictions on 5 new samples...")
X_new = rand(MvNormal(zeros(n_features), I), 5)'
X_new[1, 2] = NaN # Sample 1 is missing feature 2
X_new[3, 5] = NaN # Sample 3 is missing feature 5
X_new[4, :] .= NaN # Sample 4 is missing all features

# Predict class labels (0 or 1)
predictions = LogisticSAEM.predict(model, X_new)
# Predict class probabilities
pred_probs = LogisticSAEM.predict_proba(model, X_new)

println("\nPredicted classes: ", predictions)
println("Predicted probabilities for class 1: ", round.(pred_probs[:, 2], digits=3))
println("="^50)
```
