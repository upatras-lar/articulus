#pragma once

#include <articulus/algorithm/detail/aba_factors.hpp>
#include <articulus/algorithm/detail/direct_kept.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace articulus
{

    /**
     * @brief Opaque ABA factorization for one robot, kept across forward, JVP, and VJP calls.
     *
     * Fill with `aba_keep_factors()` or `step_keep_factors()` and pass to `aba_jvp_from_factors()`,
     * `aba_vjp_from_factors()`, `step_jvp_from_factors()`, or `step_vjp_from_factors()` to skip
     * recomputing ABA's inward factorization pass across repeated matrix-free sweeps.
     */
    template <class T> class AbaFactors
    {
    public:
        explicit AbaFactors(const Workspace<T>& workspace) :
            factors_(workspace), a_(static_cast<std::size_t>(workspace.nv))
        { }

        std::size_t nv() const noexcept { return a_.size(); }
        const T* acceleration() const noexcept { return a_.data(); }

        detail::AbaFactors<T>& raw() noexcept { return factors_; }
        const detail::AbaFactors<T>& raw() const noexcept { return factors_; }
        T* acceleration_data() noexcept { return a_.data(); }

    private:
        detail::AbaFactors<T> factors_;
        std::vector<T> a_;
    };

    /**
     * @brief Opaque direct-solver factorization (`M`, `Jc`, contact frames, Delassus Cholesky /
     * pseudo-inverse state, primal acceleration or velocity jump, and contact forces or impulses)
     * for one robot, kept across forward, JVP, and VJP calls.
     */
    template <class T> class ConstrainedAbaFactors
    {
    public:
        ConstrainedAbaFactors(const Model<T>& model, const ContactSet<T>& contacts) :
            ConstrainedAbaFactors(model.view(), contacts)
        { }

        ConstrainedAbaFactors(const ModelView<T>& model, const ContactSet<T>& contacts) :
            layout_(detail::make_direct_factor_layout<T>(
                model.coordinate_parent, model.nv, contacts.force_dimension(), contacts.size(), 1)),
            kept_(layout_.per_robot_factors()),
            a_(static_cast<std::size_t>(model.nv)),
            lambda_(static_cast<std::size_t>(contacts.force_dimension()))
        { }

        int nv() const noexcept { return layout_.n; }
        int force_dimension() const noexcept { return layout_.m; }
        int contact_count() const noexcept { return layout_.count; }
        const T* acceleration() const noexcept { return a_.data(); }
        const T* lambda() const noexcept { return lambda_.data(); }
        ConstraintResult<T> result() const noexcept { return result_; }

        const detail::DirectFactorLayout<T>& layout() const noexcept { return layout_; }
        std::vector<T>& kept() noexcept { return kept_; }
        const std::vector<T>& kept() const noexcept { return kept_; }
        std::vector<T>& primal_a() noexcept { return a_; }
        const std::vector<T>& primal_a() const noexcept { return a_; }
        std::vector<T>& primal_lambda() noexcept { return lambda_; }
        const std::vector<T>& primal_lambda() const noexcept { return lambda_; }
        void set_result(ConstraintResult<T> r) noexcept { result_ = r; }

    private:
        detail::DirectFactorLayout<T> layout_;
        std::vector<T> kept_;
        std::vector<T> a_;
        std::vector<T> lambda_;
        ConstraintResult<T> result_ { };
    };

    namespace detail
    {

        template <class T>
        ConstraintDirect<T> load_scalar_direct_factors(const ModelView<T>& model,
            Workspace<T>& workspace, const ContactSet<T>& set,
            const ConstraintSettings<T>& settings, const ConstrainedAbaFactors<T>& factors)
        {
            if (settings.solver != ConstraintSolver::Direct) {
                throw std::invalid_argument(
                    "scalar ConstrainedAbaFactors requires ConstraintSolver::Direct");
            }
            if (factors.nv() != model.nv || factors.force_dimension() != set.force_dimension()
                || factors.contact_count() != set.size()) {
                throw std::invalid_argument(
                    "ConstrainedAbaFactors dimensions do not match model and contacts");
            }
            require_degrees_of_freedom(model.nv, set);
            reserve_constraints(workspace, set);
            const std::size_t size
                = constraint_dense_size<T>(model.nv, set.force_dimension(), set.size());
            if (workspace.constraint_dense.size() < size) {
                workspace.constraint_dense.resize(size);
            }
            auto scratch = constraint_dense_layout(
                workspace.constraint_dense.data(), model, set.view(), settings);
            copy_direct_factors_soa<false>(
                scratch, factors.layout(), const_cast<T*>(factors.kept().data()), 0);
            return { scratch, model.nv, set.force_dimension() };
        }

    } // namespace detail

    // =========================================================================
    // Unconstrained ABA and step: keep_factors / jvp_from_factors / vjp_from_factors
    // =========================================================================

    /** @brief Forward dynamics (ABA) keeping its factorization in `factors` for JVP/VJP reuse. */
    template <class T>
    void aba_keep_factors(const Model<T>& model, Workspace<T>& workspace, AbaFactors<T>& factors,
        const T* q, const T* v, const T* tau, T* a,
        const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
        detail::aba_keep_factors_unchecked(
            model.view(), workspace, factors.raw(), q, v, tau, external_forces, a, contacts);
        std::copy_n(a, factors.nv(), factors.acceleration_data());
    }

    /** @brief Forward-mode (JVP) companion to `aba_keep_factors()`, reusing `factors`. */
    template <class T>
    void aba_jvp_from_factors(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const AbaFactors<T>& factors, const T* q, const T* v, const T* dq, const T* dv,
        const T* dtau, T* da, const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr,
        const ContactForces<T>* contacts = nullptr,
        const ParameterTangents<T>* param_tangents = nullptr)
    {
        detail::aba_jvp_from_factors_unchecked(model.view(), workspace, jvp,
            const_cast<detail::AbaFactors<T>&>(factors.raw()), q, v, factors.acceleration(), dq, dv,
            dtau, external_forces, external_force_tangents, da, contacts, param_tangents);
    }

    /** @brief Reverse-mode (VJP) companion to `aba_keep_factors()`, reusing `factors`. */
    template <class T>
    void aba_vjp_from_factors(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const AbaFactors<T>& factors, const T* q, const T* v, const T* tau, const T* a_bar,
        T* tau_bar, T* q_bar, T* v_bar, const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr,
        ParameterCotangents<T>* param_cotangents = nullptr)
    {
        detail::aba_vjp_from_factors_unchecked(model.view(), workspace, vjp,
            const_cast<detail::AbaFactors<T>&>(factors.raw()), q, v, tau, factors.acceleration(),
            a_bar, external_forces, tau_bar, q_bar, v_bar, contacts, param_cotangents);
    }

    /** @brief Semi-implicit Euler step keeping its ABA factorization in `factors`. */
    template <class T>
    void step_keep_factors(const Model<T>& model, Workspace<T>& workspace, AbaFactors<T>& factors,
        const T* q, const T* v, const T* tau, T dt, T* q_next, T* v_next,
        const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
        const auto mview = model.view();
        const std::size_t nv = static_cast<std::size_t>(mview.nv);
        T* a = workspace.step_storage(nv);
        aba_keep_factors(model, workspace, factors, q, v, tau, a, external_forces, contacts);
        for (std::size_t i = 0; i < nv; ++i) {
            v_next[i] = v[i] + dt * a[i];
        }
        integrate(mview, q, v_next, dt, q_next);
    }

    /** @brief Forward-mode (JVP) companion to `step_keep_factors()`, reusing `factors`. */
    template <class T>
    void step_jvp_from_factors(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const AbaFactors<T>& factors, const T* q, const T* v, const T* dq, const T* dv,
        const T* dtau, T dt, T* q_next, T* v_next, T* dq_next, T* dv_next,
        const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr,
        const ContactForces<T>* contacts = nullptr,
        const ParameterTangents<T>* param_tangents = nullptr)
    {
        const auto mview = model.view();
        const std::size_t nv = static_cast<std::size_t>(mview.nv);
        if (factors.nv() != nv) {
            throw std::invalid_argument("AbaFactors dimension does not match model");
        }
        T* da = workspace.step_storage(nv);
        aba_jvp_from_factors(model, workspace, jvp, factors, q, v, dq, dv, dtau, da,
            external_forces, external_force_tangents, contacts, param_tangents);
        detail::step_advance_jvp_scalar(
            mview, q, v, factors.acceleration(), dq, dv, da, dt, q_next, v_next, dq_next, dv_next);
    }

    /** @brief Reverse-mode (VJP) companion to `step_keep_factors()`, reusing `factors`. */
    template <class T>
    void step_vjp_from_factors(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const AbaFactors<T>& factors, const T* q, const T* v, const T* tau, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar,
        const SpatialForce<T>* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr,
        ParameterCotangents<T>* param_cotangents = nullptr)
    {
        const auto mview = model.view();
        const std::size_t nv = static_cast<std::size_t>(mview.nv);
        if (factors.nv() != nv) {
            throw std::invalid_argument("AbaFactors dimension does not match model");
        }
        T* scratch = workspace.step_storage(nv * 3);
        T* q_bar_int = scratch;
        T* v_bar_tot = scratch + nv;
        T* a_bar = scratch + nv * 2;
        detail::step_vjp_integrate_pullback(
            mview, q, v_next, dt, q_next_bar, v_next_bar, q_bar_int, v_bar_tot, a_bar);
        aba_vjp_from_factors(model, workspace, vjp, factors, q, v, tau, a_bar, tau_bar, q_bar,
            v_bar, external_forces, contacts, param_cotangents);
        for (std::size_t i = 0; i < nv; ++i) {
            if (q_bar != nullptr) {
                q_bar[i] += q_bar_int[i];
            }
            if (v_bar != nullptr) {
                v_bar[i] += v_bar_tot[i];
            }
        }
    }

    // =========================================================================
    // Direct constrained dynamics, step, and impulse: keep_factors / jvp / vjp
    // =========================================================================

    /** @brief Direct `constrained_aba` keeping its factorization and primal `(a, lambda)`. */
    template <class T>
    ConstraintResult<T> constrained_aba_keep_factors(const Model<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, ConstrainedAbaFactors<T>& factors, const T* q, const T* v,
        const T* tau, const ConstraintSettings<T>& settings, T* a, T* lambda,
        const T* references = nullptr, const SpatialForce<T>* external_forces = nullptr)
    {
        const auto mview = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::validate_workspace(mview, workspace);
#endif
        if (settings.solver != ConstraintSolver::Direct) {
            throw std::invalid_argument(
                "scalar ConstrainedAbaFactors requires ConstraintSolver::Direct");
        }
        if (factors.nv() != mview.nv || factors.force_dimension() != set.force_dimension()
            || factors.contact_count() != set.size()) {
            throw std::invalid_argument(
                "ConstrainedAbaFactors dimensions do not match model and contacts");
        }
        auto direct = detail::constraint_direct(mview, workspace, set, settings, q);
        const std::size_t n = static_cast<std::size_t>(mview.nv);
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        T* vectors = workspace.constraint_vectors.data();
        T* values = workspace.constraint_values.data();
        ConstraintResult<T> result { };
        detail::constraint_run(mview, workspace, nullptr, nullptr, set, q, v, references,
            external_forces, static_cast<const SpatialForce<T>*>(nullptr), [&](auto& context) {
                result = detail::direct_primal(
                    direct, context, mview, settings, tau, a, lambda, vectors + 2 * n, values + 2 * m);
            });
        detail::copy_direct_factors_soa<true>(
            direct.dense, factors.layout(), factors.kept().data(), 0);
        std::copy_n(a, n, factors.primal_a().data());
        std::copy_n(lambda, m, factors.primal_lambda().data());
        factors.set_result(result);
        return result;
    }

    /** @brief Forward-mode (JVP) companion to `constrained_aba_keep_factors()`, reusing `factors`. */
    template <class T>
    ConstraintResult<T> constrained_aba_jvp_from_factors(const Model<T>& model,
        Workspace<T>& workspace, JvpWorkspace<T>& jvp, const ContactSet<T>& set,
        const ConstrainedAbaFactors<T>& factors, const T* q, const T* v, const T* dq, const T* dv,
        const T* dtau, const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references = nullptr, const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr,
        const ParameterTangents<T>* param_tangents = nullptr)
    {
        const auto mview = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::validate_workspace(mview, workspace);
        detail::validate_jvp_workspace(mview, jvp);
#endif
        auto direct = detail::load_scalar_direct_factors(mview, workspace, set, settings, factors);
        const std::size_t n = static_cast<std::size_t>(mview.nv);
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        if (a != nullptr) {
            std::copy_n(factors.acceleration(), n, a);
        }
        if (lambda != nullptr) {
            std::copy_n(factors.lambda(), m, lambda);
        }
        T* vectors = workspace.constraint_vectors.data();
        T* values = workspace.constraint_values.data();
        detail::constraint_run(mview, workspace, &jvp, nullptr, set, q, v, references,
            external_forces, external_force_tangents, [&](auto& context) {
                const SpatialMotion<T> root { Vec3<T> { }, -mview.gravity };
                context.dq_input = dq;
                context.dv_input = dv;
                context.param_tangents = param_tangents;
                detail::algorithm_core::constrained_aba_tangent_rhs(context, root, settings,
                    factors.acceleration(), factors.lambda(), dtau, vectors, vectors + n, values,
                    values + m);
                detail::direct_solve(direct, vectors + n, values + m, da, dlambda);
                if (detail::direct_singular(direct)) {
                    detail::direct_multiplier_lift(direct, factors.lambda(), vectors);
                    detail::algorithm_core::redundant_multiplier_local_tangent(
                        context, vectors, factors.lambda(), values);
                    detail::direct_combine_range_and_nullspace(direct, dlambda, values, 1);
                }
            });
        return factors.result();
    }

    /** @brief Reverse-mode (VJP) companion to `constrained_aba_keep_factors()`, reusing `factors`. */
    template <class T>
    ConstraintResult<T> constrained_aba_vjp_from_factors(const Model<T>& model,
        Workspace<T>& workspace, VjpWorkspace<T>& vjp, const ContactSet<T>& set,
        const ConstrainedAbaFactors<T>& factors, const T* q, const T* v, const T* a_bar,
        const T* lambda_bar, const ConstraintSettings<T>& settings, T* lambda, T* q_bar, T* v_bar,
        T* tau_bar, const T* references = nullptr, const SpatialForce<T>* external_forces = nullptr,
        ParameterCotangents<T>* param_cotangents = nullptr)
    {
        const auto mview = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::validate_workspace(mview, workspace);
        detail::validate_vjp_workspace(mview, vjp);
#endif
        auto direct = detail::load_scalar_direct_factors(mview, workspace, set, settings, factors);
        const std::size_t n = static_cast<std::size_t>(mview.nv);
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        if (lambda != nullptr) {
            std::copy_n(factors.lambda(), m, lambda);
        }
        if (q_bar != nullptr) {
            std::fill(q_bar, q_bar + n, T(0));
        }
        if (v_bar != nullptr) {
            std::fill(v_bar, v_bar + n, T(0));
        }
        if (param_cotangents != nullptr) {
            zero_parameter_cotangents(*param_cotangents, mview.njoints, mview.nv);
        }
        T* vectors = workspace.constraint_vectors.data();
        T* values = workspace.constraint_values.data();
        detail::constraint_run(mview, workspace, nullptr, &vjp, set, q, v, references,
            external_forces, static_cast<const SpatialForce<T>*>(nullptr), [&](auto& context) {
                const SpatialMotion<T> root { Vec3<T> { }, -mview.gravity };
                T* y = values;
                T* eta = values + 2 * m;
                bool has_eta = false;
                if (lambda_bar != nullptr) {
                    if (detail::direct_singular(direct)) {
                        has_eta = detail::direct_split_cotangent(direct, lambda_bar, y, eta);
                        detail::negate_values(y, direct.m);
                    } else {
                        for (std::size_t c = 0; c < m; ++c) {
                            y[c] = -lambda_bar[c];
                        }
                    }
                } else {
                    for (std::size_t c = 0; c < m; ++c) {
                        y[c] = T(0);
                    }
                }
                detail::direct_solve(direct, a_bar, y, tau_bar, y);
                detail::negate_values(y, direct.m);
                context.q_bar_output = q_bar;
                context.v_bar_output = v_bar;
                context.a_bar_output = vectors + n;
                context.param_cotangents = param_cotangents;
                detail::algorithm_core::constrained_aba_pullback(context, root, settings,
                    factors.acceleration(), factors.lambda(), vectors, y, values + m, tau_bar);
                if (has_eta) {
                    detail::direct_multiplier_lift(direct, factors.lambda(), vectors);
                    detail::algorithm_core::add_redundant_multiplier_vjp(
                        context, vectors, factors.lambda(), eta);
                }
            });
        return factors.result();
    }

    /** @brief Direct `constrained_step` keeping its factorization and primal `(a, lambda)`. */
    template <class T>
    ConstraintResult<T> constrained_step_keep_factors(const Model<T>& model,
        Workspace<T>& workspace, const ContactSet<T>& set, ConstrainedAbaFactors<T>& factors,
        const T* q, const T* v, const T* tau, T dt, const ConstraintSettings<T>& settings,
        T* q_next, T* v_next, T* lambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
        const auto mview = model.view();
        const std::size_t nv = static_cast<std::size_t>(mview.nv);
        T* scratch = workspace.step_storage(nv * 2);
        T* a = scratch;
        T* tau_eff = scratch + nv;
        const T* tau_input = tau;
        if (applied != nullptr) {
            contact_jacobian_transpose_matvec(mview, workspace, *applied, q, tau_eff);
            for (std::size_t i = 0; i < nv; ++i) {
                tau_eff[i] += tau[i];
            }
            tau_input = tau_eff;
        }
        const ConstraintResult<T> result = constrained_aba_keep_factors(model, workspace, set,
            factors, q, v, tau_input, settings, a, lambda, references, external_forces);
        for (std::size_t i = 0; i < nv; ++i) {
            v_next[i] = v[i] + dt * a[i];
        }
        integrate(mview, q, v_next, dt, q_next);
        return result;
    }

    /** @brief Forward-mode (JVP) companion to `constrained_step_keep_factors()`, reusing `factors`. */
    template <class T>
    ConstraintResult<T> constrained_step_jvp_from_factors(const Model<T>& model,
        Workspace<T>& workspace, JvpWorkspace<T>& jvp, const ContactSet<T>& set,
        const ConstrainedAbaFactors<T>& factors, const T* q, const T* v, const T* dq, const T* dv,
        const T* dtau, T dt, const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
        T* dq_next, T* dv_next, T* dlambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr,
        const ParameterTangents<T>* param_tangents = nullptr)
    {
        const auto mview = model.view();
        const std::size_t nv = static_cast<std::size_t>(mview.nv);
        T* scratch = workspace.step_storage(nv * 3);
        T* da = scratch;
        T* tau_eff = scratch + nv;
        T* dtau_eff = scratch + nv * 2;
        const T* dtau_input = dtau;
        if (applied != nullptr) {
            detail::contact_jacobian_transpose_matvec_jvp_impl(
                mview, workspace, *applied, q, dq, param_tangents, tau_eff, dtau_eff);
            if (dtau != nullptr) {
                for (std::size_t i = 0; i < nv; ++i) {
                    dtau_eff[i] += dtau[i];
                }
            }
            dtau_input = dtau_eff;
        }
        const ConstraintResult<T> result = constrained_aba_jvp_from_factors(model, workspace, jvp,
            set, factors, q, v, dq, dv, dtau_input, settings, static_cast<T*>(nullptr), lambda, da,
            dlambda, references, external_forces, external_force_tangents, param_tangents);
        detail::step_advance_jvp_scalar(
            mview, q, v, factors.acceleration(), dq, dv, da, dt, q_next, v_next, dq_next, dv_next);
        return result;
    }

    /** @brief Reverse-mode (VJP) companion to `constrained_step_keep_factors()`, reusing `factors`. */
    template <class T>
    ConstraintResult<T> constrained_step_vjp_from_factors(const Model<T>& model,
        Workspace<T>& workspace, VjpWorkspace<T>& vjp, const ContactSet<T>& set,
        const ConstrainedAbaFactors<T>& factors, const T* q, const T* v, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const SpatialForce<T>* external_forces = nullptr,
        ParameterCotangents<T>* param_cotangents = nullptr)
    {
        const auto mview = model.view();
        const std::size_t nv = static_cast<std::size_t>(mview.nv);
        T* scratch = workspace.step_storage(nv * 5);
        T* q_bar_int = scratch;
        T* v_bar_tot = scratch + nv;
        T* a_bar = scratch + nv * 2;
        T* tau_eff = scratch + nv * 3;
        T* q_bar_applied = scratch + nv * 4;

        detail::step_vjp_integrate_pullback(
            mview, q, v_next, dt, q_next_bar, v_next_bar, q_bar_int, v_bar_tot, a_bar);

        const ConstraintResult<T> result = constrained_aba_vjp_from_factors(model, workspace, vjp,
            set, factors, q, v, a_bar, lambda_bar, settings, lambda, q_bar, v_bar, tau_bar,
            references, external_forces, param_cotangents);

        if (applied != nullptr) {
            detail::contact_jacobian_transpose_matvec_vjp_impl(mview, workspace, *applied, q,
                tau_bar, tau_eff, q_bar != nullptr ? q_bar_applied : static_cast<T*>(nullptr),
                param_cotangents, false);
            if (q_bar != nullptr) {
                for (std::size_t i = 0; i < nv; ++i) {
                    q_bar[i] += q_bar_applied[i];
                }
            }
        }
        for (std::size_t i = 0; i < nv; ++i) {
            if (q_bar != nullptr) {
                q_bar[i] += q_bar_int[i];
            }
            if (v_bar != nullptr) {
                v_bar[i] += v_bar_tot[i];
            }
        }
        return result;
    }

    /** @brief Direct `impulse_dynamics` keeping its factorization, velocity jump, and impulse. */
    template <class T>
    ConstraintResult<T> impulse_dynamics_keep_factors(const Model<T>& model,
        Workspace<T>& workspace, const ContactSet<T>& set, ConstrainedAbaFactors<T>& factors,
        const T* q, const T* v, T restitution, const ConstraintSettings<T>& settings, T* v_plus,
        T* impulse)
    {
        const auto mview = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::validate_workspace(mview, workspace);
        detail::require_restitution(restitution, "impulse_dynamics_keep_factors: restitution");
#endif
        if (settings.solver != ConstraintSolver::Direct) {
            throw std::invalid_argument(
                "scalar ConstrainedAbaFactors requires ConstraintSolver::Direct");
        }
        if (factors.nv() != mview.nv || factors.force_dimension() != set.force_dimension()
            || factors.contact_count() != set.size()) {
            throw std::invalid_argument(
                "ConstrainedAbaFactors dimensions do not match model and contacts");
        }
        auto direct = detail::constraint_direct(mview, workspace, set, settings, q);
        const std::size_t n = static_cast<std::size_t>(mview.nv);
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        T* values = workspace.constraint_values.data();
        ConstraintResult<T> result { };
        detail::constraint_run(
            mview, workspace, nullptr, nullptr, set, q, v, nullptr, [&](auto& context) {
                T* free = values + 2 * m;
                detail::algorithm_core::impulse_free_residual(context, restitution, free);
                detail::direct_frames(direct, context);
                detail::negate_values(free, direct.m);
                result.iterations = detail::direct_solve(
                    direct, static_cast<const T*>(nullptr), free, v_plus, impulse);
                detail::negate_values(free, direct.m);
                result.residual = detail::direct_residual(direct, v_plus, free);
                result.converged = result.residual <= settings.tolerance;
                result.compatible = result.converged || !detail::direct_singular(direct)
                    || direct.dense.solve.is_compatible(settings.tolerance);
            });
        detail::copy_direct_factors_soa<true>(
            direct.dense, factors.layout(), factors.kept().data(), 0);
        // Store pre-addition velocity jump `dv_jump = v_plus - v` in `factors.primal_a()`.
        std::copy_n(v_plus, n, factors.primal_a().data());
        std::copy_n(impulse, m, factors.primal_lambda().data());
        factors.set_result(result);
        for (std::size_t i = 0; i < n; ++i) {
            v_plus[i] += v[i];
        }
        return result;
    }

    /** @brief Forward-mode (JVP) companion to `impulse_dynamics_keep_factors()`. */
    template <class T>
    ConstraintResult<T> impulse_dynamics_jvp_from_factors(const Model<T>& model,
        Workspace<T>& workspace, JvpWorkspace<T>& jvp, const ContactSet<T>& set,
        const ConstrainedAbaFactors<T>& factors, const T* q, const T* v, T restitution, const T* dq,
        const T* dv, const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus,
        T* dimpulse, const ParameterTangents<T>* param_tangents = nullptr)
    {
        const auto mview = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::validate_workspace(mview, workspace);
        detail::validate_jvp_workspace(mview, jvp);
        detail::require_restitution(restitution, "impulse_dynamics_jvp_from_factors: restitution");
#endif
        auto direct = detail::load_scalar_direct_factors(mview, workspace, set, settings, factors);
        const std::size_t n = static_cast<std::size_t>(mview.nv);
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        const T* dv_jump = factors.acceleration();
        const T* imp_kept = factors.lambda();
        if (impulse != nullptr) {
            std::copy_n(imp_kept, m, impulse);
        }
        T* vectors = workspace.constraint_vectors.data();
        T* values = workspace.constraint_values.data();
        detail::constraint_run(
            mview, workspace, &jvp, nullptr, set, q, v, nullptr, [&](auto& context) {
                T* w = vectors + 2 * n;
                T* dw = vectors + 3 * n;
                T* zero = vectors + 4 * n;
                for (std::size_t i = 0; i < n; ++i) {
                    w[i] = dv_jump[i] + (T(1) + restitution) * v[i];
                    dw[i] = dv != nullptr ? (T(1) + restitution) * dv[i] : T(0);
                    zero[i] = T(0);
                }
                context.v_input = zero;
                context.dv_input = zero;
                context.dq_input = dq;
                context.param_tangents = param_tangents;
                detail::algorithm_core::impulse_dynamics_tangent_rhs(
                    context, dv_jump, imp_kept, w, dw, vectors, vectors + n, values, values + m);
                detail::direct_solve(direct, vectors + n, values + m, dv_plus, dimpulse);
                if (detail::direct_singular(direct)) {
                    detail::direct_multiplier_lift(direct, imp_kept, vectors);
                    detail::algorithm_core::redundant_multiplier_local_tangent(
                        context, vectors, imp_kept, values);
                    detail::direct_combine_range_and_nullspace(direct, dimpulse, values, 1);
                }
            });
        for (std::size_t i = 0; i < n; ++i) {
            if (v_plus != nullptr) {
                v_plus[i] = dv_jump[i] + v[i];
            }
            if (dv != nullptr) {
                dv_plus[i] += dv[i];
            }
        }
        return factors.result();
    }

    /** @brief Reverse-mode (VJP) companion to `impulse_dynamics_keep_factors()`. */
    template <class T>
    ConstraintResult<T> impulse_dynamics_vjp_from_factors(const Model<T>& model,
        Workspace<T>& workspace, VjpWorkspace<T>& vjp, const ContactSet<T>& set,
        const ConstrainedAbaFactors<T>& factors, const T* q, const T* v, T restitution,
        const T* v_plus_bar, const T* impulse_bar, const ConstraintSettings<T>& settings, T* v_plus,
        T* impulse, T* q_bar, T* v_bar, ParameterCotangents<T>* param_cotangents = nullptr)
    {
        const auto mview = model.view();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::validate_workspace(mview, workspace);
        detail::validate_vjp_workspace(mview, vjp);
        detail::require_restitution(restitution, "impulse_dynamics_vjp_from_factors: restitution");
#endif
        auto direct = detail::load_scalar_direct_factors(mview, workspace, set, settings, factors);
        const std::size_t n = static_cast<std::size_t>(mview.nv);
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        const T* dv_jump = factors.acceleration();
        const T* imp_kept = factors.lambda();
        if (impulse != nullptr) {
            std::copy_n(imp_kept, m, impulse);
        }
        T* vectors = workspace.constraint_vectors.data();
        T* values = workspace.constraint_values.data();
        T* through = vectors + 5 * n;
        if (q_bar != nullptr) {
            std::fill(q_bar, q_bar + n, T(0));
        }
        std::fill(through, through + n, T(0));
        if (param_cotangents != nullptr) {
            zero_parameter_cotangents(*param_cotangents, mview.njoints, mview.nv);
        }
        detail::constraint_run(
            mview, workspace, nullptr, &vjp, set, q, v, nullptr, [&](auto& context) {
                T* w = vectors + 2 * n;
                T* zero = vectors + 3 * n;
                T* w1 = vectors + n;
                for (std::size_t i = 0; i < n; ++i) {
                    w[i] = dv_jump[i] + (T(1) + restitution) * v[i];
                    zero[i] = T(0);
                }
                T* y = values;
                T* eta = values + 2 * m;
                bool has_eta = false;
                if (impulse_bar != nullptr) {
                    if (detail::direct_singular(direct)) {
                        has_eta = detail::direct_split_cotangent(direct, impulse_bar, y, eta);
                        detail::negate_values(y, direct.m);
                    } else {
                        for (std::size_t c = 0; c < m; ++c) {
                            y[c] = -impulse_bar[c];
                        }
                    }
                } else {
                    for (std::size_t c = 0; c < m; ++c) {
                        y[c] = T(0);
                    }
                }
                detail::direct_solve(direct, v_plus_bar, y, w1, y);
                detail::negate_values(y, direct.m);
                context.v_input = zero;
                context.dv_input = zero;
                context.q_bar_output = q_bar;
                context.v_bar_output = v_bar;
                context.a_bar_output = through;
                context.param_cotangents = param_cotangents;
                detail::algorithm_core::impulse_dynamics_pullback(
                    context, dv_jump, imp_kept, w, w1, vectors, vectors + 4 * n, y, values + m);
                if (has_eta) {
                    detail::direct_multiplier_lift(direct, imp_kept, vectors);
                    detail::algorithm_core::add_redundant_multiplier_vjp(
                        context, vectors, imp_kept, eta);
                }
            });
        for (std::size_t i = 0; i < n; ++i) {
            if (v_plus != nullptr) {
                v_plus[i] = dv_jump[i] + v[i];
            }
            if (v_bar != nullptr) {
                v_bar[i] = v_plus_bar[i] + (T(1) + restitution) * through[i];
            }
        }
        return factors.result();
    }

} // namespace articulus
