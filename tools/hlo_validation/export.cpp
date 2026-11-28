#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>

#include "jax_types.h"
#include "jax_functions.h"
#include "jax_logger.h"
#include "jax_vm.h"
#include "tracer.h"
#include "grad.h"
#include "HLO_emitter.h"

using namespace jax;
using enum dtype_t;

namespace {

    struct test_case {
        std::string name;
        expression jaxpr;
    };

    std::vector<test_case> cases;

    void optimise(expression& jaxpr) {
        bool changed = true;
        while (changed) {
            changed = false;
            changed |= jaxpr.eliminate_common_subexpressions();
            changed |= jaxpr.rewrite_terms();
            changed |= jaxpr.eliminate_dead_code();
        }
    }

    void add_case(const std::string& name, jaxpr_builder& builder) {
        expression raw = builder.jaxpr;
        expression optimised = builder.get_jaxpr();
        cases.push_back({name + "_raw", raw});
        cases.push_back({name, optimised});

        if (optimised.outvals.size() != 1 || !optimised.outvals[0].get_shape().empty()) return;

        expression grad_jaxpr = grad(optimised);
        cases.push_back({name + "_grad", grad_jaxpr});
        optimise(grad_jaxpr);
        cases.push_back({name + "_grad_opt", grad_jaxpr});
    }

    void write_array(std::ostream& stream, const array_t& array) {
        const std::vector<size_t>& shape = array.get_type().get_shape();
        stream << to_string(array.get_type().get_dtype()) << ' ' << shape.size();
        for (size_t dim: shape) stream << ' ' << dim;
        stream.precision(17);
        for (double value: array.get_value()) stream << ' ' << value;
        stream << '\n';
    }

    void elementwise_case() {
        jaxpr_builder builder {};
        auto x = builder.register_tracer(F32, 4);
        auto y = builder.register_tracer(F32, 4);
        auto r = sin(x) * cos(y) + exp(x) / y - log(y) + sqrt(x) * rsqrt(y) + tanh(x) + logistic(y)
            + max(x, y) - min(x, y) + pow(x, y) + integer_pow(x, 3) + (-x) + (x + 0.0f) * 1.0f;
        builder.register_output(reduce_sum(r, {0}));
        add_case("elementwise", builder);
    }

    void compare_select_case() {
        jaxpr_builder builder {};
        auto x = builder.register_tracer(F32, 2, 3);
        auto y = builder.register_tracer(F32, 2, 3);
        builder.register_output(reduce_sum(select(x < y, x, y) + select(x >= y, x * 2.0f, y), {0, 1}));
        add_case("compare_select", builder);
    }

    void nway_select_case() {
        jaxpr_builder builder {};
        auto index = builder.register_tracer(I32, 2, 3);
        auto p = builder.register_tracer(F32, 2, 3);
        auto q = builder.register_tracer(F32, 2, 3);
        auto r = builder.register_tracer(F32, 2, 3);
        builder.register_output(reduce_sum(select(index, p, q, r) * p, {0, 1}));
        add_case("nway_select", builder);
    }

    void reductions_case() {
        jaxpr_builder builder {};
        auto x = builder.register_tracer(F32, 3, 4);
        builder.register_output(reduce_sum(reduce_max(x, {1}), {0}) + reduce_sum(reduce_min(x, {0}), {0}));
        add_case("reductions", builder);
    }

    void dot_general_case() {
        jaxpr_builder builder {};
        auto x = builder.register_tracer(F32, 2, 3, 4);
        auto w = builder.register_tracer(F32, 2, 4, 5);
        auto m = builder.register_tracer(F32, 5, 6);
        auto h = dot_general(x, w, {2}, {1}, {0}, {0});
        auto k = dot_general(h, m, {2}, {0}, {}, {});
        builder.register_output(reduce_sum(tanh(k), {0, 1, 2}));
        add_case("dot_general", builder);
    }

    void shape_ops_case() {
        jaxpr_builder builder {};
        auto x = builder.register_tracer(F32, 2, 3);
        auto t = transpose(x, {1, 0});
        auto c = concatenate(std::tuple{reshape(t, {6}), reshape(x, {6})}, 0);
        auto s = slice(c, {1}, {11}, {2});
        auto p = pad(s, array_t::build_fill(type_t{F32}, 0.5), {{1, 2, 1}});
        auto b = broadcast_in_dim(p, {3, 12}, {1});
        builder.register_output(reduce_sum(b * b, {0, 1}));
        add_case("shape_ops", builder);
    }

    void convert_case() {
        jaxpr_builder builder {};
        auto x = builder.register_tracer(F32, 3);
        auto y = builder.register_tracer(F64, 3);
        builder.register_output(reduce_sum(convert_element_type(x, F64) * y + x, {0}));
        add_case("convert", builder);
    }

    void switch_case() {
        jaxpr_builder builder {};
        auto i = builder.register_tracer(I32);
        auto j = builder.register_tracer(I32);
        auto x = builder.register_tracer(F32, 2, 2);
        auto y = builder.register_tracer(F64, 2, 2);
        auto k = array_t::build(F32, {4, 2, 2}, [](auto& is) -> double { return is[0] + is[1] + is[2]; });
        auto z = switch_on(i < j, std::tuple{
            [&k](auto&& x_, auto&& y_) { return x_ + y_ - k; },
            [&k](const auto& x_, const auto& y_) { return x_ * y_ * k; }}, x, y);
        builder.register_output(reduce_sum(z, {0, 1, 2}));
        add_case("switch", builder);
    }

    void scan_case() {
        jaxpr_builder builder {};
        auto k0 = builder.register_tracer(F32, 3);
        auto k1 = builder.register_tracer(F32, 2, 3);
        auto k2 = builder.register_tracer(F32);
        auto acc0 = builder.register_tracer(F32, 3);
        auto sum0 = builder.register_tracer(F32);
        auto mat0 = builder.register_tracer(F32, 2, 3);
        auto xs = builder.register_tracer(F32, 4, 3);
        auto ws = builder.register_tracer(F32, 4);
        auto ms = builder.register_tracer(F32, 4, 2, 3);

        auto f = [](auto k0, auto k1, auto k2, auto acc, auto sum, auto mat, auto x, auto w, auto m) {
            auto acc2 = acc + x * w * k0;
            auto sum2 = sum + w * k2;
            auto mat2 = mat * k1 + m;
            return std::tuple{acc2, sum2, mat2, acc2 + x * k0, reduce_sum(mat2, {1}) + sum2, mat2 * k1};
        };

        auto results = scan(f, std::tuple{k0, k1, k2}, std::tuple{acc0, sum0, mat0}, std::tuple{xs, ws, ms}, 4);
        auto a = reduce_sum(std::get<0>(results) * k0, {0});
        auto b = std::get<1>(results) * k2;
        auto c = reduce_sum(std::get<2>(results) * k1, {0, 1});
        auto d = reduce_sum(std::get<3>(results) * xs, {0, 1});
        auto e = reduce_sum(std::get<4>(results), {0, 1}) * reduce_sum(ws, {0});
        auto g = reduce_sum(std::get<5>(results) * ms, {0, 1, 2});
        builder.register_output(a + b + c + d + e + g);
        add_case("scan", builder);
    }

    void segment_softmax_case() {
        jaxpr_builder builder {};
        auto index = builder.register_tracer(array_t::build(I32, {100}, [](const std::vector<size_t>& is) -> double {
            return is[0] / 10;
        }));
        auto x = builder.register_tracer(F32, 100);
        auto exp_x = exp(x);
        auto denom = builder.zeros(10).at(index).add(exp_x);
        builder.register_output(reduce_sum(exp_x / denom.at(index).get(), {0}));
        add_case("segment_softmax", builder);
    }

    void gather_scatter_case() {
        jaxpr_builder builder {};
        auto x = builder.register_tracer(F32, 5, 4);
        auto u = builder.register_tracer(F32, 3, 4);
        auto index = builder.register_tracer(I32, 3);
        auto unique_index = array_t::build(I32, {3}, [](const std::vector<size_t>& is) -> double {
            return 4 - 2 * is[0];
        });
        auto gathered = x.at(index).get();
        auto set = x.at(unique_index).set(u);
        auto added = x.at(index).add(u);
        auto multiplied = x.at(index).multiply(u);
        auto maxed = x.at(index).max(u);
        auto mined = x.at(index).min(u);
        builder.register_output(reduce_sum(gathered * u, {0, 1})
            + reduce_sum(set + added + multiplied + maxed + mined, {0, 1}));
        add_case("gather_scatter", builder);
    }

    void optimisation_case() {
        jaxpr_builder builder {};
        auto x = builder.register_tracer(F32, 4);
        auto y = builder.register_tracer(F32, 4);
        auto s = builder.register_tracer(F32);
        auto t = builder.register_tracer(F32);
        auto m = builder.register_tracer(F32, 2, 2);
        auto combined = (x + 0.0f) * 1.0f + (x - 0.0f) / 1.0f + -(-1.0f * x) + pow(y, 2.0f)
            + (sin(x) + sin(x)) + reshape(reshape(x, {2, 2}), {4}) + reduce_sum(x, {});
        builder.register_output(reduce_sum(combined, {0}));
        builder.register_output(reduce_sum(broadcast_in_dim(s, {4}, {}) + broadcast_in_dim(t, {4}, {}), {0}));
        builder.register_output(reduce_sum(broadcast_in_dim(broadcast_in_dim(s, {4}, {}), {2, 4}, {1}), {0, 1}));
        builder.register_output(reduce_sum(transpose(m, {0, 1}) + transpose(transpose(m, {1, 0}), {1, 0}), {0, 1}));
        add_case("optimisation", builder);
    }
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: hlo_export <output directory>\n";
        return 1;
    }

    const std::filesystem::path out_dir = argv[1];
    std::filesystem::create_directories(out_dir);

    elementwise_case();
    compare_select_case();
    nway_select_case();
    reductions_case();
    dot_general_case();
    shape_ops_case();
    convert_case();
    switch_case();
    scan_case();
    segment_softmax_case();
    gather_scatter_case();
    optimisation_case();

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> real(0.5, 1.5);
    std::uniform_int_distribution<int> small_int(0, 2);

    int failures = 0;
    for (const auto& [name, jaxpr]: cases) {
        std::vector<array_t> inputs;
        for (const var_t& var: jaxpr.invars) {
            dtype_t dtype = var.get_dtype();
            inputs.push_back(array_t::build(dtype, var.get_shape(), [&](const std::vector<size_t>&) -> double {
                if (dtype == F32 || dtype == F64) return real(rng);
                if (dtype == BOOL) return small_int(rng) % 2;
                return small_int(rng);
            }));
        }

        std::vector<array_t> expected;
        std::string hlo;
        try {
            expected = jax_vm{jaxpr}.run(inputs);
            hlo = emit_stablehlo(jaxpr);
        } catch (const std::exception& e) {
            std::cerr << "failed " << name << ": " << e.what() << '\n';
            failures++;
            continue;
        }

        std::ofstream(out_dir / (name + ".mlir")) << hlo;

        std::ofstream jaxpr_file(out_dir / (name + ".jaxpr"));
        jaxpr_file << jaxpr;

        std::ofstream inputs_file(out_dir / (name + ".inputs"));
        for (const array_t& array: inputs) write_array(inputs_file, array);

        std::ofstream expected_file(out_dir / (name + ".expected"));
        for (const array_t& array: expected) write_array(expected_file, array);
    }

    std::cout << "exported " << cases.size() - failures << " of " << cases.size() << " cases to " << out_dir << '\n';
    return failures == 0 ? 0 : 1;
}
