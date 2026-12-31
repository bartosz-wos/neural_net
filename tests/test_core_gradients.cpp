// Finite-difference check of the core layers: every parameter gradient and the
// input gradient, against L = sum(G * output) with a fixed random G.
//
// Shapes are small and non-square, and batch / sequence length is above 1, so
// that transposed and unaccumulated terms cannot hide. Parameters are redrawn at
// O(1) scale: some layers initialise at 0.01, where wrong terms are tiny.
#include "nn/activations/activations.h"
#include "nn/layers/attention/transformer.h"
#include "nn/layers/convolutions/conv_layer.h"
#include "nn/layers/dense/embedding.h"
#include "nn/layers/normalization/batch_norm.h"
#include "nn/layers/normalization/layer_norm.h"
#include "nn/layers/normalization/rms_norm.h"
#include "nn/layers/pooling/pool_layer.h"
#include "nn/layers/recurrent/gru.h"
#include "nn/layers/recurrent/lstm.h"
#include "nn/layers/recurrent/lstm_bidirectional.h"
#include "nn/layers/recurrent/rnn.h"
#include "nn/utils/gradient_check.h"
#include <iostream>
#include <random>
#include <string>
#include <type_traits>

static int passed = 0, failed = 0;

static void check(const std::string& name, bool ok, const std::string& detail = "") {
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << name;
    if (!detail.empty()) std::cout << "  " << detail;
    std::cout << std::endl;
    ++(ok ? passed : failed);
}

static std::mt19937 rng(20261231);

static void randomize(Tensor& t, double scale = 0.8) {
    std::uniform_real_distribution<double> d(-scale, scale);
    for (double& v : t.data) v = d(rng);
}

static Tensor random_tensor(size_t r, size_t c, double scale = 1.0) {
    Tensor t(r, c);
    randomize(t, scale);
    return t;
}

template<typename L>
static std::vector<Tensor> copy_gradients(L& layer) {
    std::vector<Tensor> out;
    for (Tensor* g : layer.gradients()) out.push_back(*g);
    return out;
}

template<typename L>
static GradCheckResult run_check(L& layer, const Tensor& input, bool check_input = true) {
    layer.zero_grad();
    Tensor out = layer.forward(input);
    return check_gradients(layer, input, random_tensor(out.rows, out.cols), check_input);
}

template<typename L>
static void check_layer(const std::string& name, L& layer, const Tensor& input,
                        bool check_input = true) {
    for (Tensor* p : layer.parameters()) randomize(*p);
    GradCheckResult r = run_check(layer, input, check_input);
    check(name + " gradients", r.ok && r.checked > 0 && r.max_numerical > 1e-3,
          "worst=" + std::to_string(r.worst_error) + (r.ok ? "" : "  " + r.message));

    // zero_grad() must clear everything, so a second pass repeats the first.
    if (layer.parameters().empty()) return;
    Tensor g = random_tensor(1, 1);
    layer.zero_grad();
    Tensor out = layer.forward(input);
    g = random_tensor(out.rows, out.cols);
    layer.backward(g, 0.0);
    std::vector<Tensor> first = copy_gradients(layer);
    layer.zero_grad();
    layer.forward(input);
    layer.backward(g, 0.0);
    std::vector<Tensor> second = copy_gradients(layer);
    bool same = first.size() == second.size();
    for (size_t i = 0; same && i < first.size(); ++i) same = first[i].data == second[i].data;
    check(name + " repeats after zero_grad()", same);
}

// ---- The checker itself: known-bad layers must be rejected ----

enum class Bug { None, Doubled, WrongSign, Zero, WrongInput };

struct BuggyDense : Dense {
    Bug bug;
    explicit BuggyDense(Bug b) : Dense(3, 2), bug(b) {}
    Tensor backward(const Tensor& g, double lr) override {
        Tensor gx = Dense::backward(g, lr);
        if (bug == Bug::Doubled) grad_weights = grad_weights * 2.0;
        if (bug == Bug::WrongSign) grad_weights = grad_weights * -1.0;
        if (bug == Bug::Zero) grad_weights.fill(0.0);
        if (bug == Bug::WrongInput) gx = gx * 1.01;
        return gx;
    }
};

static void test_checker() {
    std::cout << "-- The checker rejects known-bad layers --" << std::endl;
    const std::pair<Bug, const char*> cases[] = {
        {Bug::None, "correct layer accepted"}, {Bug::Doubled, "doubled gradient rejected"},
        {Bug::WrongSign, "wrong sign rejected"}, {Bug::Zero, "zero gradient rejected"},
        {Bug::WrongInput, "wrong input gradient rejected"}};
    for (const auto& c : cases) {
        // Also at 1e-4 scale: the error floor must not hide small gradients.
        for (double scale : {1.0, 1e-4}) {
            BuggyDense layer(c.first);
            Tensor x = random_tensor(4, 3), g = random_tensor(4, 2, scale);
            check(std::string(c.second) + (scale < 1 ? " (small G)" : ""),
                  check_gradients(layer, x, g).ok == (c.first == Bug::None));
        }
    }
    BuggyDense good(Bug::None);
    check("check_gradient_mse accepts a correct layer",
          check_gradient_mse(good, random_tensor(4, 3), random_tensor(4, 2)));
}

// ---- Layers ----

// Some activations only map whole tensors, so they do not fit Activation<F>.
// This adapter runs either kind and differentiates it with derivative().
template<typename F>
struct Elementwise {
    F f;
    Tensor x;
    Tensor forward(const Tensor& input) {
        x = input;
        if constexpr (std::is_invocable_r_v<double, const F&, double>) return input.apply(f);
        else return f(input);
    }
    Tensor backward(const Tensor& g, double) {
        Tensor out(g.rows, g.cols);
        for (size_t i = 0; i < g.data.size(); ++i) out.data[i] = g.data[i] * f.derivative(x.data[i]);
        return out;
    }
    std::vector<Tensor*> parameters() { return {}; }
    std::vector<Tensor*> gradients() { return {}; }
    void zero_grad() {}
};

template<typename F>
static void check_activation(const std::string& name, F f) {
    Elementwise<F> layer{f, Tensor()};
    // Both signs and the saturated regions, away from the kinks at 0 and +-3.
    Tensor x({{-4.3, -2.1, -0.9, -0.35}, {0.4, 0.8, 1.7, 3.6}});
    check_layer(name, layer, x);
}

// GRU's sequence mode is a separate entry point; expose it as forward().
struct GruSequence {
    GRU gru;
    Tensor prefix;  // if set, run first so that x starts from a non-zero state
    GruSequence(size_t in, size_t hidden) : gru(in, hidden) {}
    Tensor forward(const Tensor& x) {
        if (prefix.rows > 0) gru.forward_sequence(prefix);
        return gru.forward_sequence(x);
    }
    Tensor backward(const Tensor& g, double lr) { return gru.backward(g, lr); }
    std::vector<Tensor*> parameters() { return gru.parameters(); }
    std::vector<Tensor*> gradients() { return gru.gradients(); }
    void zero_grad() { gru.zero_grad(); }
};

static void test_layers() {
    std::cout << "-- Core layers --" << std::endl;
    { Dense l(3, 5); check_layer("Dense", l, random_tensor(4, 3)); }
    {   // Inputs are token ids, so there is no input gradient. Token 2 repeats.
        Embedding l(5, 3);
        check_layer("Embedding", l, Tensor({{0, 2, 4}, {2, 2, 1}}), false);
    }

    check_activation("ReLU", ReLU());
    check_activation("LeakyReLU", LeakyReLU());
    check_activation("PReLU", PReLU());
    check_activation("ELU", ELU());
    check_activation("SELU", SELU());
    check_activation("Sigmoid", Sigmoid());
    check_activation("Tanh", Tanh());
    check_activation("Softplus", Softplus());
    check_activation("GELU", GELU());
    check_activation("Swish", Swish());
    check_activation("Mish", Mish());
    check_activation("Snake", Snake());
    check_activation("TanhPlus", TanhPlus());
    check_activation("HardSigmoid", HardSigmoid());
    check_activation("HardSwish", HardSwish());

    { Conv2D l(2, 3, 3, 2, 5, 4); check_layer("Conv2D", l, random_tensor(2, 40)); }
    {   // Different stride, padding and dilation on each axis.
        Conv2D l(2, 3, 3, 2, 6, 5, 2, 1, 1, 2, 1, 2);
        check_layer("Conv2D stride/pad/dilation", l, random_tensor(2, 60));
    }
    { MaxPool2D l(3, 2, 5, 4, 2, 1); check_layer("MaxPool2D", l, random_tensor(2, 40)); }
    { AvgPool2D l(3, 2, 5, 4, 2, 1); check_layer("AvgPool2D", l, random_tensor(2, 40)); }
    // Sizes chosen so that no window is empty; see TODO.md on seq_out.
    { MaxPool1D l(2, 5, 3, 2); check_layer("MaxPool1D", l, random_tensor(2, 15)); }
    { AvgPool1D l(2, 5, 3, 2); check_layer("AvgPool1D", l, random_tensor(2, 15)); }

    { LayerNorm l(5); check_layer("LayerNorm", l, random_tensor(3, 5)); }
    { RMSNorm l(5); check_layer("RMSNorm", l, random_tensor(3, 5)); }
    { BatchNorm1D l(3); check_layer("BatchNorm1D (training)", l, random_tensor(5, 3)); }
    {
        BatchNorm1D l(3);
        l.forward(random_tensor(5, 3));  // give the running statistics real values
        l.set_training(false);
        check_layer("BatchNorm1D (eval)", l, random_tensor(5, 3));
    }

    { SimpleRNN l(3, 4, 5); check_layer("SimpleRNN", l, random_tensor(2, 15)); }
    { LSTM l(3, 4, 1); check_layer("LSTM one step", l, random_tensor(2, 3)); }
    { LSTM l(3, 4, 5); check_layer("LSTM", l, random_tensor(2, 15)); }
    { BiLSTM l(3, 4, 5); check_layer("BiLSTM", l, random_tensor(2, 15)); }
    { GruSequence l(3, 4); check_layer("GRU sequence", l, random_tensor(5, 3)); }
    {   // Input only: parameter gradients are truncated at the carried state.
        GruSequence l(3, 4);
        for (Tensor* p : l.parameters()) randomize(*p);
        l.prefix = random_tensor(3, 3);
        Tensor x = random_tensor(5, 3), g = random_tensor(5, 4);
        l.zero_grad();
        l.forward(x);
        Tensor analytic = l.backward(g, 0.0);
        struct InputOnly {
            GruSequence& l;
            Tensor gx;
            Tensor forward(const Tensor& in) { return l.forward(in); }
            Tensor backward(const Tensor&, double) { return gx; }
            std::vector<Tensor*> parameters() { return {}; }
            std::vector<Tensor*> gradients() { return {}; }
            void zero_grad() { l.zero_grad(); }
        } probe{l, analytic};
        GradCheckResult r = check_gradients(probe, x, g);
        check("GRU sequence input gradient from a carried state", r.ok, r.ok ? "" : r.message);
    }

    { MultiHeadAttention l(6, 2); check_layer("MultiHeadAttention", l, random_tensor(6, 4)); }
    { TransformerBlock l(6, 3); check_layer("TransformerBlock", l, random_tensor(6, 4)); }
}

int main() {
    test_checker();
    test_layers();
    std::cout << "\n=== Summary: " << passed << " passed, " << failed << " failed ===" << std::endl;
    return failed ? 1 : 0;
}
