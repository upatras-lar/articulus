#pragma once

// clang-format off
/**
 * @file contacts.hpp
 * @brief Contacts at frames: point forces and wrenches that the dynamics take as an optional input.
 *
 * @details
 * A contact acts at the origin of a frame. A point contact carries a 3D force, a wrench contact a full wrench
 * (torque first, as every 6-vector here). Its coordinates are the frame's own axes (`Local`), world axes at the frame
 * origin (`LocalWorldAligned`), or, for a wrench, world axes about the world origin (`World`). A point force has no
 * moment of its own, so for it `World` means world axes, as `LocalWorldAligned` does.
 *
 * The forces of a set are one array: each contact's 3 or 6 values in the set's order (`offset`, `dimension`).
 * They are the forces the environment applies to the robot, so with contact Jacobian @f$J_c@f$ the dynamics are
 * @f$M a+h=\tau+J_c^{\mathsf T}\lambda@f$.
 */
// clang-format on

#include <articulus/math/constants.hpp>
#include <articulus/model/model.hpp>
#include <articulus/spatial/reference.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace articulus
{

    // clang-format off
    /** @brief What a contact transmits: a 3D force at the frame origin, or a full wrench. */
    // clang-format on
    enum class ContactKind : std::uint8_t
    {
        Point,
        Wrench,
    };

    // clang-format off
    /** @brief One contact: a frame, what it transmits, and the coordinates of its force. */
    // clang-format on
    struct Contact
    {
        int frame { };
        ContactKind kind { ContactKind::Point };
        ReferenceFrame reference { ReferenceFrame::LocalWorldAligned };
    };

    // clang-format off
    /**
     * @brief How the constrained dynamics are solved.
     *
     * `Recursive` iterates on the forces with ABA on the penalized inertias (@f$O(N_b)@f$ per refinement).
     * `Direct` solves the Delassus system: CRBA's @f$M=L^{\mathsf T}DL@f$ factored on the tree's sparsity,
     * @f$G=J_cM^{-1}J_c^{\mathsf T}@f$ from that factor, and its Cholesky factorization, exact whenever @f$G@f$ is not
     * singular. For redundant contacts (a singular @f$G@f$) it refines proximally with `mu`, or with `mu` 0 takes the
     * least-norm solution of @f$G@f$'s eigendecomposition.
     */
    // clang-format on
    enum class ConstraintSolver : std::uint8_t
    {
        Recursive,
        Direct,
    };

    // clang-format off
    /**
     * @brief How Baumgarte position stabilization (`Kp`) measures contact placement error.
     *
     * `Full`: stabilize against `references` on all active axes (`SE(3)` logarithm for isotropic
     * `Wrench` gains, decoupled `SO(3) x R^3` per-axis in the contact's coordinates for anisotropic
     * 6-vector gains, and 3D position error for `Point` contacts; requires `references`).
     * `Plane`: stabilize contact with a surface whose unit normal is the reference frame's local
     * @f$+z@f$ axis (world @f$+z@f$, @f$z=0@f$ when `references` is null) — normal height
     * (@f$K_{p,5}@f$) and, for `Wrench` contacts, surface-normal alignment of the contact frame's
     * local @f$+z@f$ axis (@f$K_{p,0}, K_{p,1}@f$), leaving tangent translation and yaw/spin about
     * the normal completely free (velocity-damped by `Kd` only).
     */
    // clang-format on
    enum class BaumgarteMode : std::uint8_t
    {
        Full,
        Plane,
    };

    // clang-format off
    /**
     * @brief Diagonal Baumgarte gain (angular x, y, z then linear x, y, z).
     *
     * Implicitly constructible and assignable from a scalar (broadcast to all 6 axes) so existing
     * `settings.Kp = 100.0` code continues to work unchanged, while also supporting per-axis gains
     * `{rx, ry, rz, x, y, z}`.
     */
    // clang-format on
    template <class T> struct BaumgarteGain
    {
        T v[6] { };

        ARTICULUS_HD constexpr BaumgarteGain() = default;
        ARTICULUS_HD constexpr BaumgarteGain(T s) : v { s, s, s, s, s, s } { }
        ARTICULUS_HD constexpr BaumgarteGain(T rx, T ry, T rz, T x, T y, T z)
            : v { rx, ry, rz, x, y, z }
        { }
        constexpr BaumgarteGain(const std::array<T, 6>& a)
            : v { a[0], a[1], a[2], a[3], a[4], a[5] }
        { }

        ARTICULUS_HD constexpr BaumgarteGain& operator=(T s)
        {
            for (int i = 0; i < 6; ++i) {
                v[i] = s;
            }
            return *this;
        }

        ARTICULUS_HD constexpr T& operator[](int i) { return v[i]; }
        ARTICULUS_HD constexpr const T& operator[](int i) const { return v[i]; }

        ARTICULUS_HD constexpr bool any_nonzero() const
        {
            return v[0] != T(0) || v[1] != T(0) || v[2] != T(0) || v[3] != T(0) || v[4] != T(0)
                || v[5] != T(0);
        }

        ARTICULUS_HD constexpr bool plane_any_nonzero() const
        {
            return v[0] != T(0) || v[1] != T(0) || v[5] != T(0);
        }

        ARTICULUS_HD constexpr bool is_isotropic() const
        {
            return v[1] == v[0] && v[2] == v[0] && v[3] == v[0] && v[4] == v[0] && v[5] == v[0];
        }

        bool all_finite() const
        {
            for (int i = 0; i < 6; ++i) {
                if (!std::isfinite(v[i])) {
                    return false;
                }
            }
            return true;
        }
    };

    // clang-format off
    /**
     * @brief Settings of the constrained dynamics (`constrained_aba`, `impulse_dynamics`).
     *
     * The contacts are solved by a proximal (augmented-Lagrangian) iteration whose inner solve is ABA with each
     * contact's constrained directions given a stiffness @f$1/\mu@f$. Each refinement shrinks the error along an
     * eigenvector of the Delassus matrix with eigenvalue @f$\sigma@f$ by @f$\mu/(\mu+\sigma)@f$: smaller `mu`
     * converges in fewer refinements but conditions the inner solve worse, and the solution carries a roundoff of about
     * @f$\epsilon/\mu@f$ relative to its size. `mu` starts at `mu` and decreases when the refinements stall. The
     * iteration stops once the norm of the contact accelerations' residual is below `tolerance`, or after
     * `max_iterations` refinements; the forces' error is then about `tolerance` over the Delassus matrix's smallest
     * eigenvalue. The `Direct` solver uses `mu` only for a singular Delassus matrix.
     *
     * `Kp` and `Kd` are diagonal Baumgarte gains (`BaumgarteGain<T>`, constructible from a scalar
     * broadcast to all 6 axes or per-axis `{rx, ry, rz, x, y, z}`): the contacts drive the
     * frame-independent contact accelerations to zero (classical point acceleration
     * @f$R^{\mathsf T}\ddot p = 0@f$ for `Point` contacts, and spatial acceleration
     * @f$J_c a + \dot J_c v = 0@f$ for `Wrench` contacts) plus velocity damping
     * @f$K_d J_c v@f$ and position stabilization governed by `baumgarte_mode`: `BaumgarteMode::Full`
     * stabilizes against `references` on all active axes (`SE(3)` logarithm for isotropic `Wrench`
     * gains, decoupled `SO(3) x R^3` per-axis in the contact's coordinates for anisotropic 6-vector
     * gains, and 3D position error for `Point` contacts), while `BaumgarteMode::Plane` stabilizes
     * normal height (@f$K_{p,5}@f$) and, for `Wrench` contacts, surface-normal alignment of local
     * @f$+z@f$ (@f$K_{p,0}, K_{p,1}@f$) against the reference plane's @f$+z@f$ normal (defaulting to
     * horizontal ground @f$z = 0@f$ when `references` is null), leaving tangent translation and
     * yaw/spin free. Note that for a `Local` `Point` contact this is the frame-independent
     * classical acceleration (identical across `Local`, `LocalWorldAligned`, and `World`), which
     * differs from @f$\frac{d}{dt}(J_{c,\mathrm{local}} v)@f$ by @f$-\omega\times v@f$.
     *
     * With `warm_start` the `Recursive` solver starts from the forces already in its output (`lambda` of
     * `constrained_aba`, `impulse` of `impulse_dynamics`), in the contacts' coordinates, instead of zero: passing
     * back the previous step's forces in a simulation loop typically leaves nothing to refine. With redundant
     * contacts the forces then converge to the solution nearest that guess (in the contacts' frames) rather than to
     * the one of least norm. The `Direct` solver ignores it.
     */
    // clang-format on
    template <class T> struct ConstraintSettings
    {
        ConstraintSolver solver { ConstraintSolver::Recursive };
        T mu { math::constants<T>::epsilon > T(1e-12) ? T(1e-3) : T(1e-4) };
        int max_iterations { 50 };
        T tolerance { math::constants<T>::epsilon > T(1e-12) ? T(1e-5) : T(1e-10) };
        // Adaptive mu: when a refinement does not shrink the residual's norm by `mu_stall`, mu is
        // multiplied by `mu_decrease`, down to `mu_min` (mu_min = mu keeps it fixed).
        T mu_min { math::constants<T>::epsilon > T(1e-12) ? T(1e-5) : T(1e-9) };
        T mu_decrease { T(0.1) };
        T mu_stall { T(0.5) };
        BaumgarteGain<T> Kp { };
        BaumgarteGain<T> Kd { };
        BaumgarteMode baumgarte_mode { BaumgarteMode::Full };
        // Start from the forces in the output array instead of zero (Recursive only).
        bool warm_start { false };
    };

    /** @brief What the iteration of the constrained dynamics did: refinements taken, final
     * residual, whether the residual met the tolerance, and whether the constraint RHS was
     * compatible with the contact Jacobian range. */
    template <class T> struct ConstraintResult
    {
        int iterations { };
        T residual { };
        bool converged { true };
        bool compatible { true };
    };

    // clang-format off
    /**
     * @brief Plain arrays of a contact set, for the algorithm cores (host or device memory).
     */
    // clang-format on
    template <class T> struct ContactSetView
    {
        int count { };
        int force_dimension { };
        const std::int32_t* frame { };
        const std::int32_t* body { };
        const std::int32_t* offset { };
        const std::uint8_t* kind { };
        const std::uint8_t* reference { };
        // The frame's transform from its body (Xframe), one per contact.
        const SpatialTransform<T>* placement { };

        ARTICULUS_HD bool is_point(int contact) const
        {
            return kind[contact] == static_cast<std::uint8_t>(ContactKind::Point);
        }

        ARTICULUS_HD int dimension(int contact) const { return is_point(contact) ? 3 : 6; }

        ARTICULUS_HD ReferenceFrame coordinates(int contact) const
        {
            const auto value = static_cast<ReferenceFrame>(reference[contact]);
            // A pure force does not depend on the reference point: world axes either way.
            return is_point(contact) && value == ReferenceFrame::World
                ? ReferenceFrame::LocalWorldAligned
                : value;
        }

        // Whether some contact's force turns relative to its body as the body moves.
        ARTICULUS_HD bool has_world_coordinates() const
        {
            for (int contact = 0; contact < count; ++contact) {
                if (coordinates(contact) != ReferenceFrame::Local) {
                    return true;
                }
            }
            return false;
        }
    };

    // clang-format off
    /**
     * @brief A validated list of contacts of a model, with the arrays its algorithms read.
     *
     * Built once and reused. The same set serves every robot of a batch; each robot has its own forces, and an
     * inactive contact is a zero force.
     */
    // clang-format on
    template <class T> class ContactSet
    {
    public:
        ContactSet(const Model<T>& model, std::vector<Contact> contacts) :
            contacts_(std::move(contacts))
        {
            const int count = static_cast<int>(contacts_.size());
            frame_.reserve(contacts_.size());
            body_.reserve(contacts_.size());
            offset_.reserve(contacts_.size());
            kind_.reserve(contacts_.size());
            reference_.reserve(contacts_.size());
            placement_.reserve(contacts_.size());
            for (int index = 0; index < count; ++index) {
                const Contact& contact = contacts_[static_cast<std::size_t>(index)];
                if (contact.frame < 0 || contact.frame >= model.num_frames()) {
                    throw std::out_of_range("ContactSet: contact " + std::to_string(index)
                        + " names frame " + std::to_string(contact.frame)
                        + ", which the model does not have");
                }
                if (contact.kind != ContactKind::Point && contact.kind != ContactKind::Wrench) {
                    throw std::invalid_argument(
                        "ContactSet: contact " + std::to_string(index) + " has an invalid kind");
                }
                if (contact.reference != ReferenceFrame::Local
                    && contact.reference != ReferenceFrame::World
                    && contact.reference != ReferenceFrame::LocalWorldAligned) {
                    throw std::invalid_argument("ContactSet: contact " + std::to_string(index)
                        + " has an invalid reference frame");
                }
                const auto& frame = model.frames()[static_cast<std::size_t>(contact.frame)];
                frame_.push_back(contact.frame);
                body_.push_back(frame.parent_body);
                offset_.push_back(force_dimension_);
                kind_.push_back(static_cast<std::uint8_t>(contact.kind));
                reference_.push_back(static_cast<std::uint8_t>(contact.reference));
                placement_.push_back(frame.Xframe);
                force_dimension_ += contact.kind == ContactKind::Point ? 3 : 6;
            }
            num_bodies_ = model.num_bodies();
        }

        int size() const { return static_cast<int>(contacts_.size()); }
        int force_dimension() const { return force_dimension_; }
        int num_bodies() const { return num_bodies_; }
        const std::vector<Contact>& contacts() const { return contacts_; }

        ContactSetView<T> view() const
        {
            return { size(), force_dimension_, frame_.data(), body_.data(), offset_.data(),
                kind_.data(), reference_.data(), placement_.data() };
        }

    private:
        std::vector<Contact> contacts_;
        std::vector<std::int32_t> frame_, body_, offset_;
        std::vector<std::uint8_t> kind_, reference_;
        std::vector<SpatialTransform<T>> placement_;
        int force_dimension_ { };
        int num_bodies_ { };
    };

} // namespace articulus
