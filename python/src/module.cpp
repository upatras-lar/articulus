#include "model.hpp"

namespace articulus_py
{
    void bind_scalar(nb::module_& m);
    void bind_simd(nb::module_& m);
    void bind_manifold(nb::module_& m);
#ifdef ARTICULUS_PYTHON_HAS_JAX_FFI
    namespace jax_ffi
    {
        void bind_jax_ffi_cpu(nb::module_& m);
    }
#endif
} // namespace articulus_py

NB_MODULE(_core, m)
{
    using namespace articulus_py;
    m.doc() = "Articulus: rigid-body dynamics (kinematics, Jacobians, center of mass, RNEA, ABA, "
              "CRBA and analytical derivatives) with float64 and float32 models.";

    nb::enum_<articulus::ReferenceFrame>(m, "ReferenceFrame",
        "Axes and origin of a returned motion or Jacobian: LOCAL (target axes and origin), "
        "LOCAL_WORLD_ALIGNED (world axes, target origin) or WORLD (world axes and origin).")
        .value("LOCAL", articulus::ReferenceFrame::Local)
        .value("LOCAL_WORLD_ALIGNED", articulus::ReferenceFrame::LocalWorldAligned)
        .value("WORLD", articulus::ReferenceFrame::World);

    nb::enum_<articulus::ContactKind>(m, "ContactKind",
        "What a contact transmits: POINT (a 3D force at the frame origin) or WRENCH (a full "
        "wrench, torque first).")
        .value("POINT", articulus::ContactKind::Point)
        .value("WRENCH", articulus::ContactKind::Wrench);

    nb::enum_<articulus::ConstraintSolver>(m, "ConstraintSolver",
        "How the constrained dynamics are solved: RECURSIVE (a proximal iteration on the forces, "
        "ABA on the penalized inertias, O(N) per refinement) or DIRECT (the dense Delassus "
        "system, exact when mu is 0, which needs contacts that are not redundant).")
        .value("RECURSIVE", articulus::ConstraintSolver::Recursive)
        .value("DIRECT", articulus::ConstraintSolver::Direct);

    nb::enum_<articulus::BaumgarteMode>(m, "BaumgarteMode",
        "How Baumgarte position stabilization (Kp) measures contact placement error: FULL "
        "(stabilize against references= on all active axes: SE(3) log for isotropic Wrench gains, "
        "decoupled SO(3) x R^3 per-axis for anisotropic 6-vector gains, 3D position for Point) or "
        "PLANE (stabilize normal height Kp[5] and, for Wrench contacts, surface-normal alignment "
        "Kp[0], Kp[1] of local +z against the reference plane's +z normal, defaulting to z=0 when "
        "references=None, leaving tangent position and yaw/spin completely free).")
        .value("FULL", articulus::BaumgarteMode::Full)
        .value("PLANE", articulus::BaumgarteMode::Plane);

    nb::class_<PyConstraintSettings>(m, "ConstraintSettings",
        "Settings of the constrained dynamics (constrained_aba, impulse_dynamics and their "
        "derivatives), for float64 and float32 models. mu is the proximal parameter (the inverse "
        "of the penalty), adapted down to mu_min by mu_decrease when a refinement does not shrink "
        "the residual by mu_stall; the iteration stops when the residual is below tolerance or "
        "after max_iterations refinements. mu, tolerance and mu_min left as None take the "
        "precision's defaults (float64: 1e-4, 1e-10, 1e-9; float32: 1e-3, 1e-5, 1e-5). Kp and Kd "
        "are Baumgarte gains, each either a scalar float or a 6-element sequence "
        "(rx, ry, rz, x, y, z). baumgarte_mode selects FULL (default, needs references= for Kp) "
        "or PLANE (surface-normal + height stabilization; works with references=None for z=0 or "
        "tilted planes via references=).")
        .def(
            "__init__",
            [](PyConstraintSettings* self, articulus::ConstraintSolver solver,
                std::optional<double> mu, int max_iterations, std::optional<double> tolerance,
                std::optional<double> mu_min, double mu_decrease, double mu_stall, nb::object Kp,
                nb::object Kd, articulus::BaumgarteMode baumgarte_mode) {
                auto [kp_v, kp_is_vec] = parse_baumgarte_gain(Kp, "Kp");
                auto [kd_v, kd_is_vec] = parse_baumgarte_gain(Kd, "Kd");
                new (self) PyConstraintSettings { solver, mu, tolerance, mu_min, max_iterations,
                    mu_decrease, mu_stall, kp_v, kd_v, kp_is_vec, kd_is_vec, baumgarte_mode };
            },
            nb::kw_only(), "solver"_a = articulus::ConstraintSolver::Recursive, "mu"_a = nb::none(),
            "max_iterations"_a = 50, "tolerance"_a = nb::none(), "mu_min"_a = nb::none(),
            "mu_decrease"_a = 0.1, "mu_stall"_a = 0.5, "Kp"_a = nb::float_(0.0),
            "Kd"_a = nb::float_(0.0), "baumgarte_mode"_a = articulus::BaumgarteMode::Full)
        .def_rw("solver", &PyConstraintSettings::solver)
        .def_rw("mu", &PyConstraintSettings::mu)
        .def_rw("max_iterations", &PyConstraintSettings::max_iterations)
        .def_rw("tolerance", &PyConstraintSettings::tolerance)
        .def_rw("mu_min", &PyConstraintSettings::mu_min)
        .def_rw("mu_decrease", &PyConstraintSettings::mu_decrease)
        .def_rw("mu_stall", &PyConstraintSettings::mu_stall)
        .def_prop_rw(
            "Kp",
            [](const PyConstraintSettings& self) {
                return gain_to_python(self.Kp, self.Kp_vector);
            },
            [](PyConstraintSettings& self, nb::object value) {
                auto [v, is_vec] = parse_baumgarte_gain(value, "Kp");
                self.Kp = v;
                self.Kp_vector = is_vec;
            })
        .def_prop_rw(
            "Kd",
            [](const PyConstraintSettings& self) {
                return gain_to_python(self.Kd, self.Kd_vector);
            },
            [](PyConstraintSettings& self, nb::object value) {
                auto [v, is_vec] = parse_baumgarte_gain(value, "Kd");
                self.Kd = v;
                self.Kd_vector = is_vec;
            })
        .def_rw("baumgarte_mode", &PyConstraintSettings::baumgarte_mode);

    nb::class_<PyConstraintResult>(m, "ConstraintResult",
        "What the iteration of the constrained dynamics did: the refinements taken, the final "
        "residual (the largest over a batch), whether the residual met the tolerance (converged), "
        "and whether the constraint RHS was compatible with the contact Jacobian range "
        "(compatible).")
        .def_ro("iterations", &PyConstraintResult::iterations)
        .def_ro("residual", &PyConstraintResult::residual)
        .def_ro("converged", &PyConstraintResult::converged)
        .def_ro("compatible", &PyConstraintResult::compatible)
        .def("__repr__", [](const PyConstraintResult& self) {
            return "<articulus.ConstraintResult iterations=" + std::to_string(self.iterations)
                + " residual=" + std::to_string(self.residual)
                + " converged=" + (self.converged ? "True" : "False")
                + " compatible=" + (self.compatible ? "True" : "False") + ">";
        });

    // Whether the library was built with its optional runtime input validation
    // (ARTICULUS_ENABLE_RUNTIME_VALIDATION).
    m.attr("has_runtime_validation") = static_cast<bool>(ARTICULUS_ENABLE_RUNTIME_VALIDATION);

    auto model64 = bind_model<double>(m, "");
    auto model32 = bind_model<float>(m, "32");
    bind_conversions(model64, model32);
    bind_urdf(m, model64);
    bind_scalar(m);
    bind_simd(m);
    bind_manifold(m);
#ifdef ARTICULUS_PYTHON_HAS_JAX_FFI
    jax_ffi::bind_jax_ffi_cpu(m);
#endif
}
