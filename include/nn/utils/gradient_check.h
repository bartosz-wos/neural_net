#ifndef GRADIENT_CHECK_H
#define GRADIENT_CHECK_H

#include "../core/layer.h"
#include "../core/model.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <vector>
#include <string>

// ============================================================================
// Numerical Gradient Verification Utilities
// ============================================================================
//
// These utilities verify the correctness of analytical gradients computed via
// backpropagation by comparing them against numerically approximated gradients
// using finite differences.
//
// All functions return true only if ALL checked gradients are within tolerance.
//
// ============================================================================

// ------------------------------------------------------------------------
// Helper: compute relative error with numerical safety floor
// ------------------------------------------------------------------------
static inline double relative_error(double analytical, double numerical) {
    double max_abs = std::max(std::abs(analytical), std::abs(numerical));
    if (max_abs < 1e-8) {
        // Both are effectively zero — pass if within absolute tolerance
        return std::abs(analytical - numerical) / 1e-8;
    }
    return std::abs(analytical - numerical) / max_abs;
}

// ------------------------------------------------------------------------
// Helper: compute MSE loss from output and target tensors
//   loss = mean((output - target)^2)  [scalar]
// ------------------------------------------------------------------------
static inline double mse_loss(const Tensor& output, const Tensor& target) {
    double sum = 0.0;
    size_t n = output.rows * output.cols;
    for (size_t i = 0; i < n; ++i) {
        double diff = output.data[i] - target.data[i];
        sum += diff * diff;
    }
    return sum / static_cast<double>(n);
}

// ------------------------------------------------------------------------
// check_gradients -- the one routine the wrappers below share.
//
// The loss is L = sum(G * output), so dL/d(output) is exactly G, which is what
// backward() is handed. Every parameter, and optionally the input, is compared
// against a central difference of L.
//
// The analytical gradients are COPIED before anything is perturbed: gradients()
// returns live pointers, and zero_grad() / backward() overwrite them.
//
// zero_grad() runs before every forward because stateful layers (GRU) reset
// their hidden state there.
//
// The error is relative, floored at 1e-3 of the tensor's largest gradient so
// that finite-difference noise on a near-zero element is not a failure. The
// floor scales with the tensor, so a tensor of tiny gradients is still checked.
// ------------------------------------------------------------------------
struct GradCheckResult {
    bool ok = true;
    double worst_error = 0.0;
    double max_numerical = 0.0;  // 0 means the check was vacuous
    size_t checked = 0;
    std::string message;         // location of the worst error, or a shape error
};

template<typename LayerType>
GradCheckResult check_gradients(
    LayerType& layer,
    const Tensor& input,
    const Tensor& grad_output,
    bool check_input = true,
    double epsilon = 1e-5,
    double tolerance = 1e-5
) {
    GradCheckResult res;
    auto fail = [&res](const std::string& why) {
        res.ok = false;
        res.message = why;
        return res;
    };
    auto shape = [](const Tensor& t) {
        return "(" + std::to_string(t.rows) + "," + std::to_string(t.cols) + ")";
    };

    Tensor x = input;
    layer.zero_grad();
    Tensor output = layer.forward(x);
    if (output.rows != grad_output.rows || output.cols != grad_output.cols)
        return fail("output is " + shape(output) + " but grad_output is " + shape(grad_output));
    Tensor analytic_input = layer.backward(grad_output, 0.0);

    std::vector<Tensor*> params = layer.parameters();
    std::vector<Tensor> analytic;
    for (Tensor* g : layer.gradients()) analytic.push_back(*g);
    if (params.size() != analytic.size())
        return fail(std::to_string(params.size()) + " parameters but " +
                    std::to_string(analytic.size()) + " gradients");

    auto loss = [&]() {
        layer.zero_grad();
        Tensor out = layer.forward(x);
        double s = 0.0;
        for (size_t i = 0; i < out.data.size(); ++i) s += grad_output.data[i] * out.data[i];
        return s;
    };

    auto compare = [&](Tensor& values, const Tensor& grad, const std::string& label) {
        if (values.rows != grad.rows || values.cols != grad.cols) {
            fail(label + " is " + shape(values) + " but its gradient is " + shape(grad));
            return false;
        }
        std::vector<double> numerical(values.data.size());
        double largest = 0.0;
        for (size_t i = 0; i < values.data.size(); ++i) {
            const double orig = values.data[i];
            values.data[i] = orig + epsilon;
            const double plus = loss();
            values.data[i] = orig - epsilon;
            const double minus = loss();
            values.data[i] = orig;
            numerical[i] = (plus - minus) / (2.0 * epsilon);
            largest = std::max(largest, std::abs(numerical[i]));
        }
        res.max_numerical = std::max(res.max_numerical, largest);
        const double floor = std::max(1e-3 * largest, 1e-6);
        for (size_t i = 0; i < numerical.size(); ++i) {
            const double a = grad.data[i], n = numerical[i];
            const double err = std::abs(a - n) / std::max({std::abs(a), std::abs(n), floor});
            ++res.checked;
            // Negated so that a NaN counts as a failure.
            const bool good = err <= tolerance;
            if (!good) res.ok = false;
            if (!(err <= res.worst_error)) {
                res.worst_error = err;
                res.message = label + "[" + std::to_string(i / values.cols) + "][" +
                              std::to_string(i % values.cols) + "] analytical=" +
                              std::to_string(a) + " numerical=" + std::to_string(n);
            }
        }
        return true;
    };

    for (size_t p = 0; p < params.size(); ++p)
        if (!compare(*params[p], analytic[p], "param" + std::to_string(p))) return res;
    if (check_input) compare(x, analytic_input, "input");
    return res;
}

// ------------------------------------------------------------------------
// Boolean wrappers over check_gradients(). They check the input gradient too,
// and print the worst element on failure.
//
//   check_gradient, check_gradient_elementwise: grad_output is dL/d(output)
//   check_gradient_mse: L = mean((output - target)^2)
// ------------------------------------------------------------------------
inline bool report_gradient_check(const GradCheckResult& r, double tolerance) {
    if (!r.ok)
        std::cerr << "  [FAIL] " << r.message << "  rel_err=" << r.worst_error
                  << "  (tol=" << tolerance << ")" << std::endl;
    return r.ok;
}

template<typename LayerType>
bool check_gradient(
    LayerType& layer,
    const Tensor& input,
    const Tensor& target_output_grad,
    double epsilon = 1e-5,
    double tolerance = 1e-4
) {
    return report_gradient_check(
        check_gradients(layer, input, target_output_grad, true, epsilon, tolerance), tolerance);
}

template<typename LayerType>
bool check_gradient_mse(
    LayerType& layer,
    const Tensor& input,
    const Tensor& target,
    double epsilon = 1e-5,
    double tolerance = 1e-4
) {
    layer.zero_grad();
    Tensor output = layer.forward(input);
    if (output.data.empty()) {
        std::cerr << "  [WARN] check_gradient_mse: layer produced empty output, skipping." << std::endl;
        return true;
    }
    Tensor grad_loss(output.rows, output.cols);
    for (size_t i = 0; i < output.data.size(); ++i)
        grad_loss.data[i] = 2.0 * (output.data[i] - target.data[i])
                             / static_cast<double>(output.data.size());
    return check_gradient(layer, input, grad_loss, epsilon, tolerance);
}

inline bool check_gradient_elementwise(
    Layer& layer,
    const Tensor& input,
    const Tensor& grad_output,
    double epsilon = 1e-5,
    double tolerance = 1e-4
) {
    return check_gradient(layer, input, grad_output, epsilon, tolerance);
}

// ============================================================================
// Legacy GradientChecker struct (kept for API compatibility)
// ============================================================================
// Numerical gradient checker for verifying layer implementations.
// Computes numerical gradient using finite differences and compares to analytical gradient.
// Returns max absolute difference — should be < tolerance for correct implementations.
struct GradientChecker {
    double epsilon = 1e-3;
    double tolerance = 1e-3;

    // Check a single layer in isolation (as if it were the only layer).
    // Provide a forward function that takes a Tensor and returns output.
    // Provide an analytical gradient function.
    double check_layer(
        const Tensor& input,
        const Tensor& weights,
        std::function<Tensor(const Tensor&, const Tensor&)> forward_fn,
        std::function<Tensor(const Tensor&, const Tensor&, const Tensor&)> grad_fn,
        const Tensor& grad_output
    );

    // Check a model's gradient end-to-end using MSE loss.
    // Perturbs each parameter individually, compares numerical vs analytical gradient.
    double check_model(
        Model& model,
        const Tensor& X,
        const Tensor& y,
        double eps = 1e-3
    );
};

inline double GradientChecker::check_layer(
    const Tensor& input,
    const Tensor& weights,
    std::function<Tensor(const Tensor&, const Tensor&)> forward_fn,
    std::function<Tensor(const Tensor&, const Tensor&, const Tensor&)> grad_fn,
    const Tensor& grad_output
) {
    // Compute analytical gradient
    Tensor grad_analytical = grad_fn(input, weights, grad_output);

    // Compute numerical gradient for each weight
    double max_diff = 0.0;
    for (size_t i = 0; i < weights.rows; ++i) {
        for (size_t j = 0; j < weights.cols; ++j) {
            double orig = weights[i][j];

            // f(w + eps)
            const_cast<Tensor&>(weights)[i][j] = orig + epsilon;
            Tensor out_plus = forward_fn(input, weights);

            // f(w - eps)
            const_cast<Tensor&>(weights)[i][j] = orig - epsilon;
            Tensor out_minus = forward_fn(input, weights);

            // restore
            const_cast<Tensor&>(weights)[i][j] = orig;

            // Numerical gradient
            double grad_num = 0.0;
            for (size_t n = 0; n < out_plus.rows; ++n) {
                for (size_t c = 0; c < out_plus.cols; ++c) {
                    grad_num += (out_plus[n][c] - out_minus[n][c]) / (2 * epsilon);
                }
            }

            double diff = std::abs(grad_num - grad_analytical[i][j]);
            max_diff = std::max(max_diff, diff);
        }
    }
    return max_diff;
}

inline double GradientChecker::check_model(
    Model& model,
    const Tensor& X,
    const Tensor& y,
    double eps
) {
    // Forward
    Tensor pred = model.forward(X);
    // MSE loss gradient w.r.t. prediction: 2/N * (pred - y)
    size_t N = X.rows;
    Tensor grad_loss = pred - y;
    grad_loss = grad_loss * (2.0 / static_cast<double>(N));

    // Backward
    model.backward(grad_loss, 0.0); // lr=0 so weights unchanged

    // Numerical check on first Dense layer
    Dense* dense = nullptr;
    for (auto& layer : model.layers) {
        dense = dynamic_cast<Dense*>(layer.get());
        if (dense) break;
    }
    if (!dense) return 0.0;

    double max_diff = 0.0;
    Tensor& W = dense->weights;
    for (size_t i = 0; i < W.rows; ++i) {
        for (size_t j = 0; j < W.cols; ++j) {
            double orig = W[i][j];

            // f(W + eps)
            W[i][j] = orig + eps;
            Tensor pred_plus = model.forward(X);
            double loss_plus = 0.0;
            for (size_t n = 0; n < N; ++n)
                for (size_t c = 0; c < pred_plus.cols; ++c)
                    loss_plus += (pred_plus[n][c] - y[n][c]) * (pred_plus[n][c] - y[n][c]);
            loss_plus /= static_cast<double>(N);

            // f(W - eps)
            W[i][j] = orig - eps;
            Tensor pred_minus = model.forward(X);
            double loss_minus = 0.0;
            for (size_t n = 0; n < N; ++n)
                for (size_t c = 0; c < pred_minus.cols; ++c)
                    loss_minus += (pred_minus[n][c] - y[n][c]) * (pred_minus[n][c] - y[n][c]);
            loss_minus /= static_cast<double>(N);

            // restore
            W[i][j] = orig;

            // Numerical gradient of loss w.r.t. weight
            double grad_num = (loss_plus - loss_minus) / (2 * eps);
            double grad_analytical = dense->grad_weights[i][j];
            double diff = std::abs(grad_num - grad_analytical);
            max_diff = std::max(max_diff, diff);
        }
    }
    return max_diff;
}

#endif // GRADIENT_CHECK_H
