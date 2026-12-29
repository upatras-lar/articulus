#include "model.hpp"

#include <articulus/viz/geometry.hpp>
#include <articulus/viz/viewer.hpp>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace articulus_py
{
    namespace
    {
        using ViewerModel = articulus::viz::ViewerModel;
        using ViewerObject = articulus::viz::ViewerObject;
        using ViewerModelBatch = articulus::viz::ViewerModelBatch;
        using ViewerObjectBatch = articulus::viz::ViewerObjectBatch;
        using VisualShape = articulus::viz::VisualShape;
        using ShapeKind = articulus::viz::ShapeKind;

        using Poses = nb::ndarray<const double, nb::ndim<3>, nb::device::cpu, nb::c_contig>;
        using BatchPoses = nb::ndarray<const double, nb::ndim<4>, nb::device::cpu, nb::c_contig>;

        template <class Array> void require_finite(const Array& array, const char* name)
        {
            for (std::size_t i = 0; i < array.size(); ++i) {
                require(std::isfinite(array.data()[i]),
                    std::string(name) + " must contain only finite values");
            }
        }

        void require_positive(const In1<double>& value, const char* name)
        {
            require_finite(value, name);
            for (std::size_t i = 0; i < value.size(); ++i) {
                require(value.data()[i] > 0.0, std::string(name) + " must contain positive values");
            }
        }

        articulus::SE3<double> checked_pose(
            const std::optional<In2<double>>& pose, const char* name = "pose")
        {
            if (!pose) {
                return articulus::SE3<double>::identity();
            }
            require_finite(*pose, name);
            return to_se3(*pose, name);
        }

        articulus::SE3<double> checked_pose_required(const In2<double>& pose, const char* name)
        {
            require_finite(pose, name);
            return to_se3(pose, name);
        }

        std::vector<articulus::SE3<double>> checked_poses(const Poses& poses)
        {
            require(poses.shape(1) == 4 && poses.shape(2) == 4, "poses must have shape (n, 4, 4)");
            require_finite(poses, "poses");
            std::vector<articulus::SE3<double>> values(poses.shape(0));
            for (std::size_t i = 0; i < values.size(); ++i) {
                const double* p = poses.data() + 16 * i;
                values[i] = { articulus::SO3<double>(articulus::Mat3<double> {
                                  p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10] }),
                    { p[3], p[7], p[11] } };
            }
            return values;
        }

        std::vector<articulus::SE3<double>> checked_batch_body_poses(const BatchPoses& poses)
        {
            require(poses.shape(2) == 4 && poses.shape(3) == 4,
                "poses must have shape (count, num_bodies, 4, 4)");
            require_finite(poses, "poses");
            const std::size_t total = poses.shape(0) * poses.shape(1);
            std::vector<articulus::SE3<double>> values(total);
            for (std::size_t i = 0; i < total; ++i) {
                const double* p = poses.data() + 16 * i;
                values[i] = { articulus::SO3<double>(articulus::Mat3<double> {
                                  p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10] }),
                    { p[3], p[7], p[11] } };
            }
            return values;
        }

        std::vector<articulus::Vec3<double>> checked_scales(const In2<double>& scales)
        {
            require(scales.shape(1) == 3, "scales must have shape (count, 3)");
            require_finite(scales, "scales");
            std::vector<articulus::Vec3<double>> values(scales.shape(0));
            for (std::size_t i = 0; i < values.size(); ++i) {
                const double* s = scales.data() + 3 * i;
                require(s[0] > 0.0 && s[1] > 0.0 && s[2] > 0.0,
                    "scales must contain positive values");
                values[i] = { s[0], s[1], s[2] };
            }
            return values;
        }

        std::vector<std::array<double, 4>> checked_colors(const In2<double>& colors)
        {
            require(colors.shape(1) == 3 || colors.shape(1) == 4,
                "colors must have shape (count, 3) or (count, 4)");
            require_finite(colors, "colors");
            const std::size_t cols = colors.shape(1);
            std::vector<std::array<double, 4>> values(colors.shape(0));
            for (std::size_t i = 0; i < values.size(); ++i) {
                const double* c = colors.data() + cols * i;
                for (std::size_t j = 0; j < cols; ++j) {
                    require(c[j] >= 0.0 && c[j] <= 1.0, "color components must be in [0, 1]");
                }
                values[i] = { c[0], c[1], c[2], cols == 4 ? c[3] : 1.0 };
            }
            return values;
        }

        VisualShape build_visual_shape(const std::string& kind,
            const std::optional<In1<double>>& size, double radius, double length,
            const std::optional<std::string>& mesh, const std::optional<In1<double>>& scale,
            const std::optional<In1<double>>& color)
        {
            VisualShape shape;
            if (kind == "box") {
                require(size.has_value(), "box objects require size=(x, y, z)");
                check_size(*size, 3, "size");
                require_positive(*size, "size");
                shape.kind = ShapeKind::Box;
                shape.box_size = to_vec3(*size, "size");
            } else if (kind == "cylinder") {
                require(std::isfinite(radius) && std::isfinite(length) && radius > 0.0
                        && length > 0.0,
                    "cylinder objects require finite positive radius and length");
                shape.kind = ShapeKind::Cylinder;
                shape.radius = radius;
                shape.length = length;
            } else if (kind == "cone") {
                require(std::isfinite(radius) && std::isfinite(length) && radius > 0.0
                        && length > 0.0,
                    "cone objects require finite positive radius and length");
                shape.kind = ShapeKind::Cone;
                shape.radius = radius;
                shape.length = length;
            } else if (kind == "sphere") {
                require(std::isfinite(radius) && radius > 0.0,
                    "sphere objects require a finite positive radius");
                shape.kind = ShapeKind::Sphere;
                shape.radius = radius;
            } else if (kind == "mesh") {
                require(mesh.has_value() && !mesh->empty(),
                    "mesh objects require mesh='path/to/file'");
                shape.kind = ShapeKind::Mesh;
                shape.mesh_path = *mesh;
                if (scale) {
                    check_size(*scale, 3, "scale");
                    require_positive(*scale, "scale");
                    shape.mesh_scale = to_vec3(*scale, "scale");
                }
            } else {
                throw nb::value_error(
                    "kind must be 'box', 'cylinder', 'cone', 'sphere' or 'mesh'");
            }
            if (color) {
                require(color->size() == 3 || color->size() == 4,
                    "color must have three RGB or four RGBA entries");
                require_finite(*color, "color");
                for (std::size_t i = 0; i < color->size(); ++i) {
                    require(color->data()[i] >= 0.0 && color->data()[i] <= 1.0,
                        "color components must be in [0, 1]");
                }
                shape.has_color = true;
                shape.color = { color->data()[0], color->data()[1], color->data()[2],
                    color->size() == 4 ? color->data()[3] : 1.0 };
            }
            return shape;
        }

        std::vector<articulus::viz::BodyVisuals> load_visuals(
            PyModel<double>& model, const std::optional<std::string>& urdf, bool collision)
        {
            if (!urdf) {
                return { };
            }
            return collision ? articulus::viz::load_urdf_collision_geometry(*urdf, model.model)
                             : articulus::viz::load_urdf_visual_geometry(*urdf, model.model);
        }

        struct PyModelInstance
        {
            ViewerModel value;

            PyModelInstance(PyModel<double>& model, const std::optional<std::string>& urdf,
                bool collision, std::string name, const std::optional<In2<double>>& pose) :
                value { name.empty() ? "model" : std::move(name), model.model,
                    load_visuals(model, urdf, collision), checked_pose(pose) }
            { }
        };

        struct PySceneObject
        {
            ViewerObject value;

            PySceneObject(std::string name, std::string kind,
                const std::optional<In1<double>>& size, double radius, double length,
                const std::optional<std::string>& mesh, const std::optional<In1<double>>& scale,
                const std::optional<In2<double>>& pose, const std::optional<In1<double>>& color) :
                value { name.empty() ? "object" : std::move(name), checked_pose(pose), { } }
            {
                value.shapes.push_back(
                    build_visual_shape(kind, size, radius, length, mesh, scale, color));
            }
        };

        struct PyModelBatch
        {
            ViewerModelBatch value;

            PyModelBatch(PyModel<double>& model, const std::optional<std::string>& urdf,
                std::size_t count, bool collision, std::string name,
                const std::optional<Poses>& poses, const std::optional<In2<double>>& colors)
            {
                require(count > 0, "count must be positive");
                value.name = name.empty() ? "model_batch" : std::move(name);
                value.model = model.model;
                value.visuals = load_visuals(model, urdf, collision);
                value.count = count;
                if (poses) {
                    value.poses = checked_poses(*poses);
                    require(value.poses.size() == count,
                        "poses length must match model batch count");
                }
                if (colors) {
                    value.colors = checked_colors(*colors);
                    require(value.colors.size() == count,
                        "colors length must match model batch count");
                }
            }
        };

        struct PyObjectBatch
        {
            ViewerObjectBatch value;

            PyObjectBatch(std::string name, std::string kind, std::size_t count,
                const std::optional<In1<double>>& size, double radius, double length,
                const std::optional<std::string>& mesh, const std::optional<In1<double>>& scale,
                const std::optional<Poses>& poses, const std::optional<In2<double>>& scales,
                const std::optional<In2<double>>& colors, const std::optional<In1<double>>& color)
            {
                require(count > 0, "count must be positive");
                value.name = name.empty() ? "object_batch" : std::move(name);
                value.count = count;
                value.shapes.push_back(
                    build_visual_shape(kind, size, radius, length, mesh, scale, color));
                if (poses) {
                    value.poses = checked_poses(*poses);
                    require(value.poses.size() == count,
                        "poses length must match object batch count");
                }
                if (scales) {
                    value.scales = checked_scales(*scales);
                    require(value.scales.size() == count,
                        "scales length must match object batch count");
                }
                if (colors) {
                    value.colors = checked_colors(*colors);
                    require(value.colors.size() == count,
                        "colors length must match object batch count");
                }
            }
        };

        struct PyRecordedVideo
        {
            articulus::viz::RecordedVideo value;
        };

        struct PyViewer
        {
            struct BatchMeta
            {
                std::size_t count;
                std::size_t nq;
                std::size_t num_bodies;
            };

            // Stored before `viewer` so scene metadata is captured before moving the scene.
            std::vector<std::size_t> nq;
            std::vector<BatchMeta> batch_meta;
            articulus::viz::Viewer viewer;

            PyViewer(const articulus::Model<double>& model,
                std::vector<articulus::viz::BodyVisuals> visuals,
                articulus::viz::ViewerOptions options) :
                nq { static_cast<std::size_t>(model.nq()) },
                viewer(model, std::move(visuals), options)
            { }

            PyViewer(articulus::viz::ViewerScene scene, articulus::viz::ViewerOptions options) :
                viewer(capture_meta(scene, nq, batch_meta), options)
            { }

            const double* configuration(std::size_t model, const In1<double>& q) const
            {
                if (model >= nq.size()) {
                    throw nb::index_error("viewer model index out of range");
                }
                if (q.size() != nq[model]) {
                    throw nb::value_error(("q must have " + std::to_string(nq[model])
                        + " entries (the model's nq); got " + std::to_string(q.size()))
                            .c_str());
                }
                return q.data();
            }

            const double* batch_configuration(std::size_t batch, const In2<double>& q) const
            {
                if (batch >= batch_meta.size()) {
                    throw nb::index_error("viewer model batch index out of range");
                }
                const BatchMeta& meta = batch_meta[batch];
                if (q.shape(0) != meta.count || q.shape(1) != meta.nq) {
                    throw nb::value_error(("q must have shape (" + std::to_string(meta.count) + ", "
                        + std::to_string(meta.nq) + "); got (" + std::to_string(q.shape(0)) + ", "
                        + std::to_string(q.shape(1)) + ")")
                            .c_str());
                }
                return q.data();
            }

        private:
            static articulus::viz::ViewerScene capture_meta(articulus::viz::ViewerScene& scene,
                std::vector<std::size_t>& nq, std::vector<BatchMeta>& batch_meta)
            {
                for (const auto& instance : scene.models) {
                    nq.push_back(static_cast<std::size_t>(instance.model.nq()));
                }
                for (const auto& batch : scene.model_batches) {
                    batch_meta.push_back({ batch.count,
                        static_cast<std::size_t>(batch.model.nq()),
                        static_cast<std::size_t>(batch.model.num_bodies()) });
                }
                return std::move(scene);
            }
        };

        struct PyViewerUpdate
        {
            articulus::viz::Viewer::Update value;
        };

        // Path of the bundled viewer.html: next to this extension's package.
        std::string bundled_frontend()
        {
            const nb::object module = nb::module_::import_("articulus");
            const nb::object directory
                = nb::module_::import_("os.path").attr("dirname")(module.attr("__file__"));
            const nb::object path
                = nb::module_::import_("os.path").attr("join")(directory, "viewer.html");
            return nb::cast<std::string>(path);
        }
    } // namespace

    void bind_viz(nb::module_& m)
    {
        using Model = PyModel<double>;
        nb::class_<PyModelInstance>(m, "ModelInstance",
            "A named robot/model instance for a multi-model Viewer scene. The model is copied; "
            "pass its URDF path to load visual or collision geometry.")
            .def(
                "__init__",
                [](PyModelInstance* self, Model& model, const std::optional<std::string>& urdf,
                    bool collision, std::string name, const std::optional<In2<double>>& pose) {
                    new (self) PyModelInstance(model, urdf, collision, std::move(name), pose);
                },
                "model"_a, "urdf"_a = nb::none(), nb::kw_only(), "collision"_a = false,
                "name"_a = "model", "pose"_a = nb::none())
            .def_prop_ro("nq", [](const PyModelInstance& self) { return self.value.model.nq(); })
            .def_prop_ro("num_bodies",
                [](const PyModelInstance& self) { return self.value.model.num_bodies(); });

        nb::class_<PySceneObject>(m, "SceneObject",
            "One independent box, cylinder, cone, sphere or mesh in a Viewer scene. The pose is a "
            "4x4 row-major homogeneous matrix; update_object can move it later.")
            .def(
                "__init__",
                [](PySceneObject* self, std::string name, std::string kind,
                    const std::optional<In1<double>>& size, double radius, double length,
                    const std::optional<std::string>& mesh, const std::optional<In1<double>>& scale,
                    const std::optional<In2<double>>& pose,
                    const std::optional<In1<double>>& color) {
                    new (self) PySceneObject(std::move(name), std::move(kind), size, radius, length,
                        mesh, scale, pose, color);
                },
                "name"_a = "object", "kind"_a = "box", nb::kw_only(), "size"_a = nb::none(),
                "radius"_a = 0.0, "length"_a = 0.0, "mesh"_a = nb::none(), "scale"_a = nb::none(),
                "pose"_a = nb::none(), "color"_a = nb::none());

        nb::class_<PyModelBatch>(m, "ModelBatch",
            "A homogeneous GPU-instanced batch of `count` copies of one robot model. All instances "
            "share one set of loaded meshes and are drawn via THREE.InstancedMesh with compact "
            "binary WebSocket updates.")
            .def(
                "__init__",
                [](PyModelBatch* self, Model& model, const std::optional<std::string>& urdf,
                    std::size_t count, bool collision, std::string name,
                    const std::optional<Poses>& poses, const std::optional<In2<double>>& colors) {
                    new (self) PyModelBatch(
                        model, urdf, count, collision, std::move(name), poses, colors);
                },
                "model"_a, "urdf"_a = nb::none(), nb::kw_only(), "count"_a = 1,
                "collision"_a = false, "name"_a = "model_batch", "poses"_a = nb::none(),
                "colors"_a = nb::none())
            .def_prop_ro("count", [](const PyModelBatch& self) { return self.value.count; })
            .def_prop_ro("nq", [](const PyModelBatch& self) { return self.value.model.nq(); })
            .def_prop_ro("num_bodies",
                [](const PyModelBatch& self) { return self.value.model.num_bodies(); });

        nb::class_<PyObjectBatch>(m, "ObjectBatch",
            "A homogeneous GPU-instanced batch of `count` independent boxes, cylinders, cones, "
            "spheres, or meshes sharing one geometry and updated with compact binary frames.")
            .def(
                "__init__",
                [](PyObjectBatch* self, std::string name, std::string kind, std::size_t count,
                    const std::optional<In1<double>>& size, double radius, double length,
                    const std::optional<std::string>& mesh, const std::optional<In1<double>>& scale,
                    const std::optional<Poses>& poses, const std::optional<In2<double>>& scales,
                    const std::optional<In2<double>>& colors,
                    const std::optional<In1<double>>& color) {
                    new (self) PyObjectBatch(std::move(name), std::move(kind), count, size, radius,
                        length, mesh, scale, poses, scales, colors, color);
                },
                "name"_a = "object_batch", "kind"_a = "box", nb::kw_only(), "count"_a = 1,
                "size"_a = nb::none(), "radius"_a = 0.0, "length"_a = 0.0, "mesh"_a = nb::none(),
                "scale"_a = nb::none(), "poses"_a = nb::none(), "scales"_a = nb::none(),
                "colors"_a = nb::none(), "color"_a = nb::none())
            .def_prop_ro("count", [](const PyObjectBatch& self) { return self.value.count; });

        nb::class_<PyRecordedVideo>(m, "RecordedVideo",
            "Encoded video data returned by Viewer.stop_recording().")
            .def_prop_ro(
                "data",
                [](const PyRecordedVideo& self) {
                    return nb::bytes(
                        reinterpret_cast<const char*>(self.value.data.data()),
                        self.value.data.size());
                },
                "Raw encoded video bytes.")
            .def_prop_ro(
                "mime_type",
                [](const PyRecordedVideo& self) { return self.value.mime_type; },
                "Container/codec MIME type reported by the browser (e.g. 'video/webm').")
            .def(
                "save",
                [](const PyRecordedVideo& self, const std::string& path) {
                    if (path.empty()) {
                        throw nb::value_error("path must not be empty");
                    }
                    std::ofstream out(path, std::ios::binary | std::ios::trunc);
                    if (!out) {
                        throw std::runtime_error("could not open output file '" + path + "'");
                    }
                    if (!self.value.data.empty()) {
                        out.write(reinterpret_cast<const char*>(self.value.data.data()),
                            static_cast<std::streamsize>(self.value.data.size()));
                    }
                    if (!out) {
                        throw std::runtime_error("failed while writing output file '" + path + "'");
                    }
                },
                "path"_a, "Write the recorded video bytes to `path`.")
            .def("__len__", [](const PyRecordedVideo& self) { return self.value.data.size(); })
            .def("__bytes__", [](const PyRecordedVideo& self) {
                return nb::bytes(
                    reinterpret_cast<const char*>(self.value.data.data()), self.value.data.size());
            });

        nb::class_<PyViewerUpdate>(m, "Update",
            "A batch of scene changes staged with the chaining methods below and applied together "
            "by Viewer.apply(), which runs forward kinematics and publishes once instead of once "
            "per change. If a model or model batch has both a configuration and body poses staged, "
            "the body poses win.")
            .def(nb::init<>())
            .def(
                "model",
                [](PyViewerUpdate& self, std::size_t model,
                    const In1<double>& q) -> PyViewerUpdate& {
                    self.value.model(model, std::vector<double>(q.data(), q.data() + q.size()));
                    return self;
                },
                "model"_a, "q"_a, nb::rv_policy::reference_internal,
                "Stage a configuration update for one model.")
            .def(
                "model_poses",
                [](PyViewerUpdate& self, std::size_t model, const Poses& poses) -> PyViewerUpdate& {
                    self.value.model_poses(model, checked_poses(poses));
                    return self;
                },
                "model"_a, "poses"_a, nb::rv_policy::reference_internal,
                "Stage a world-frame body pose update for one model.")
            .def(
                "model_pose",
                [](PyViewerUpdate& self, std::size_t model,
                    const In2<double>& pose) -> PyViewerUpdate& {
                    self.value.model_pose(model, checked_pose_required(pose, "pose"));
                    return self;
                },
                "model"_a, "pose"_a, nb::rv_policy::reference_internal,
                "Stage a world pose update for one whole model instance.")
            .def(
                "object_pose",
                [](PyViewerUpdate& self, std::size_t object,
                    const In2<double>& pose) -> PyViewerUpdate& {
                    self.value.object_pose(object, checked_pose_required(pose, "pose"));
                    return self;
                },
                "object"_a, "pose"_a, nb::rv_policy::reference_internal,
                "Stage a world pose update for one independent scene object.")
            .def(
                "model_batch",
                [](PyViewerUpdate& self, std::size_t batch,
                    const In2<double>& q) -> PyViewerUpdate& {
                    self.value.model_batch(
                        batch, std::vector<double>(q.data(), q.data() + q.size()));
                    return self;
                },
                "batch"_a, "q"_a, nb::rv_policy::reference_internal,
                "Stage a (count, nq) configuration update for a model batch.")
            .def(
                "model_batch_poses",
                [](PyViewerUpdate& self, std::size_t batch,
                    const BatchPoses& poses) -> PyViewerUpdate& {
                    self.value.model_batch_poses(batch, checked_batch_body_poses(poses));
                    return self;
                },
                "batch"_a, "poses"_a, nb::rv_policy::reference_internal,
                "Stage a (count, num_bodies, 4, 4) body pose update for a model batch.")
            .def(
                "model_batch_instance_poses",
                [](PyViewerUpdate& self, std::size_t batch, const Poses& poses) -> PyViewerUpdate& {
                    self.value.model_batch_instance_poses(batch, checked_poses(poses));
                    return self;
                },
                "batch"_a, "poses"_a, nb::rv_policy::reference_internal,
                "Stage (count, 4, 4) world placement updates for a model batch.")
            .def(
                "model_batch_colors",
                [](PyViewerUpdate& self, std::size_t batch,
                    const std::optional<In2<double>>& colors) -> PyViewerUpdate& {
                    self.value.model_batch_colors(
                        batch, colors ? checked_colors(*colors) : std::vector<std::array<double, 4>> { });
                    return self;
                },
                "batch"_a, "colors"_a, nb::rv_policy::reference_internal,
                "Stage (count, 3|4) per-instance RGBA tint updates for a model batch (None clears).")
            .def(
                "object_batch_poses",
                [](PyViewerUpdate& self, std::size_t batch, const Poses& poses) -> PyViewerUpdate& {
                    self.value.object_batch_poses(batch, checked_poses(poses));
                    return self;
                },
                "batch"_a, "poses"_a, nb::rv_policy::reference_internal,
                "Stage (count, 4, 4) world pose updates for an object batch.")
            .def(
                "object_batch_scales",
                [](PyViewerUpdate& self, std::size_t batch,
                    const std::optional<In2<double>>& scales) -> PyViewerUpdate& {
                    self.value.object_batch_scales(
                        batch, scales ? checked_scales(*scales) : std::vector<articulus::Vec3<double>> { });
                    return self;
                },
                "batch"_a, "scales"_a, nb::rv_policy::reference_internal,
                "Stage (count, 3) per-instance scale updates for an object batch (None resets to 1).")
            .def(
                "object_batch_colors",
                [](PyViewerUpdate& self, std::size_t batch,
                    const std::optional<In2<double>>& colors) -> PyViewerUpdate& {
                    self.value.object_batch_colors(
                        batch, colors ? checked_colors(*colors) : std::vector<std::array<double, 4>> { });
                    return self;
                },
                "batch"_a, "colors"_a, nb::rv_policy::reference_internal,
                "Stage (count, 3|4) per-instance RGBA color updates for an object batch (None clears).");

        nb::class_<PyViewer>(m, "Viewer",
            "A live 3D view in the browser. It supports one model with the simple constructor, "
            "a GPU-instanced batch via `count=...` or ModelBatch/ObjectBatch, or multiple "
            "ModelInstance and SceneObject entries. Also supports programmatic camera control, "
            "screenshots, and video recording.")
            .def(
                "__init__",
                [](PyViewer* self, Model& model, const std::optional<std::string>& urdf,
                    bool collision, std::optional<std::size_t> count,
                    const std::optional<Poses>& poses, const std::optional<In2<double>>& colors,
                    int port, bool open_browser) {
                    std::vector<articulus::viz::BodyVisuals> visuals;
                    if (urdf) {
                        visuals = collision
                            ? articulus::viz::load_urdf_collision_geometry(*urdf, model.model)
                            : articulus::viz::load_urdf_visual_geometry(*urdf, model.model);
                    }
                    articulus::viz::ViewerOptions options;
                    options.port = port;
                    options.open_browser = open_browser;
                    options.frontend_path = bundled_frontend();
                    if (count.has_value()) {
                        require(*count > 0, "count must be positive");
                        articulus::viz::ViewerScene scene;
                        ViewerModelBatch batch;
                        batch.name = "model_batch";
                        batch.model = model.model;
                        batch.visuals = std::move(visuals);
                        batch.count = *count;
                        if (poses) {
                            batch.poses = checked_poses(*poses);
                            require(batch.poses.size() == *count,
                                "poses length must match count");
                        }
                        if (colors) {
                            batch.colors = checked_colors(*colors);
                            require(batch.colors.size() == *count,
                                "colors length must match count");
                        }
                        scene.model_batches.push_back(std::move(batch));
                        new (self) PyViewer(std::move(scene), options);
                    } else {
                        require(!poses.has_value() && !colors.has_value(),
                            "poses and colors require count=... for an instanced model batch");
                        new (self) PyViewer(model.model, std::move(visuals), options);
                    }
                },
                "model"_a, "urdf"_a = nb::none(), nb::kw_only(), "collision"_a = false,
                "count"_a = nb::none(), "poses"_a = nb::none(), "colors"_a = nb::none(),
                "port"_a = 8765, "open_browser"_a = false,
                "The viewer keeps its own copy of the model. Pass `count=N` (with optional "
                "`poses=(N, 4, 4)` and `colors=(N, 3|4)`) to create a GPU-instanced batch. "
                "port=0 picks a free port; collision=True shows collision geometry.")
            .def(
                "__init__",
                [](PyViewer* self, const nb::sequence& instances, const nb::object& objects,
                    const nb::object& model_batches, const nb::object& object_batches, int port,
                    bool open_browser) {
                    articulus::viz::ViewerScene scene;
                    for (nb::handle item : instances) {
                        auto* instance = nb::cast<PyModelInstance*>(item);
                        require(instance != nullptr,
                            "models must contain only viz.ModelInstance objects");
                        scene.models.push_back(instance->value);
                    }
                    if (!objects.is_none()) {
                        const nb::sequence object_sequence = nb::cast<nb::sequence>(objects);
                        for (nb::handle item : object_sequence) {
                            auto* object = nb::cast<PySceneObject*>(item);
                            require(object != nullptr,
                                "objects must contain only viz.SceneObject objects");
                            scene.objects.push_back(object->value);
                        }
                    }
                    if (!model_batches.is_none()) {
                        const nb::sequence batch_sequence = nb::cast<nb::sequence>(model_batches);
                        for (nb::handle item : batch_sequence) {
                            auto* batch = nb::cast<PyModelBatch*>(item);
                            require(batch != nullptr,
                                "model_batches must contain only viz.ModelBatch objects");
                            scene.model_batches.push_back(batch->value);
                        }
                    }
                    if (!object_batches.is_none()) {
                        const nb::sequence batch_sequence = nb::cast<nb::sequence>(object_batches);
                        for (nb::handle item : batch_sequence) {
                            auto* batch = nb::cast<PyObjectBatch*>(item);
                            require(batch != nullptr,
                                "object_batches must contain only viz.ObjectBatch objects");
                            scene.object_batches.push_back(batch->value);
                        }
                    }
                    articulus::viz::ViewerOptions options;
                    options.port = port;
                    options.open_browser = open_browser;
                    options.frontend_path = bundled_frontend();
                    new (self) PyViewer(std::move(scene), options);
                },
                "models"_a, "objects"_a = nb::none(), nb::kw_only(), "model_batches"_a = nb::none(),
                "object_batches"_a = nb::none(), "port"_a = 8765, "open_browser"_a = false,
                "Build a scene from viz.ModelInstance, viz.SceneObject, viz.ModelBatch, and "
                "viz.ObjectBatch values.")
            .def(
                "update",
                [](PyViewer& self, const In1<double>& q) {
                    self.viewer.update(self.configuration(0, q));
                },
                "q"_a, "Show the configuration q (nq entries).")
            .def(
                "update_poses",
                [](PyViewer& self, const Poses& poses) {
                    self.viewer.update_poses(checked_poses(poses));
                },
                "poses"_a,
                "Show world poses (num_bodies, 4, 4), e.g. from forward_kinematics. "
                "Inputs are normalized to C-contiguous form; malformed shapes or non-finite values "
                "raise ValueError.")
            .def(
                "update_model",
                [](PyViewer& self, std::size_t model, const In1<double>& q) {
                    self.viewer.update_model(model, self.configuration(model, q));
                },
                "model"_a, "q"_a, "Update one model instance from q.")
            .def(
                "update_model_poses",
                [](PyViewer& self, std::size_t model, const Poses& poses) {
                    self.viewer.update_model_poses(model, checked_poses(poses));
                },
                "model"_a, "poses"_a,
                "Update one model instance from finite (num_bodies, 4, 4) poses. Inputs are "
                "normalized to C-contiguous form; malformed shapes or values raise ValueError.")
            .def(
                "update_model_pose",
                [](PyViewer& self, std::size_t model, const In2<double>& pose) {
                    self.viewer.update_model_pose(model, checked_pose(pose));
                },
                "model"_a, "pose"_a, "Update one model instance's world pose.")
            .def(
                "update_object",
                [](PyViewer& self, std::size_t object, const In2<double>& pose) {
                    self.viewer.update_object_pose(object, checked_pose(pose));
                },
                "object"_a, "pose"_a, "Update an independent object's 4x4 pose.")
            .def(
                "update_batch",
                [](PyViewer& self, const In2<double>& q) {
                    self.viewer.update_model_batch(0, self.batch_configuration(0, q));
                },
                "q"_a, "Update model batch 0 from a (count, nq) array of configurations.")
            .def(
                "update_batch_poses",
                [](PyViewer& self, const BatchPoses& poses) {
                    self.viewer.update_model_batch_poses(0, checked_batch_body_poses(poses));
                },
                "poses"_a,
                "Update model batch 0 from a (count, num_bodies, 4, 4) array of body poses.")
            .def(
                "update_model_batch",
                [](PyViewer& self, std::size_t batch, const In2<double>& q) {
                    self.viewer.update_model_batch(batch, self.batch_configuration(batch, q));
                },
                "batch"_a, "q"_a,
                "Update a GPU-instanced model batch from a (count, nq) configuration array.")
            .def(
                "update_model_batch_poses",
                [](PyViewer& self, std::size_t batch, const BatchPoses& poses) {
                    self.viewer.update_model_batch_poses(batch, checked_batch_body_poses(poses));
                },
                "batch"_a, "poses"_a,
                "Update a model batch from a (count, num_bodies, 4, 4) array of body poses.")
            .def(
                "update_model_batch_instance_poses",
                [](PyViewer& self, std::size_t batch, const Poses& poses) {
                    self.viewer.update_model_batch_instance_poses(batch, checked_poses(poses));
                },
                "batch"_a, "poses"_a,
                "Update a model batch's (count, 4, 4) world instance placements.")
            .def(
                "update_model_batch_colors",
                [](PyViewer& self, std::size_t batch, const std::optional<In2<double>>& colors) {
                    self.viewer.update_model_batch_colors(batch,
                        colors ? checked_colors(*colors)
                               : std::vector<std::array<double, 4>> { });
                },
                "batch"_a, "colors"_a,
                "Update a model batch's (count, 3|4) per-instance RGBA tint colors (None clears).")
            .def(
                "update_object_batch_poses",
                [](PyViewer& self, std::size_t batch, const Poses& poses) {
                    self.viewer.update_object_batch_poses(batch, checked_poses(poses));
                },
                "batch"_a, "poses"_a, "Update an object batch's (count, 4, 4) world poses.")
            .def(
                "update_object_batch_scales",
                [](PyViewer& self, std::size_t batch, const std::optional<In2<double>>& scales) {
                    self.viewer.update_object_batch_scales(batch,
                        scales ? checked_scales(*scales) : std::vector<articulus::Vec3<double>> { });
                },
                "batch"_a, "scales"_a,
                "Update an object batch's (count, 3) per-instance scales (None resets to 1).")
            .def(
                "update_object_batch_colors",
                [](PyViewer& self, std::size_t batch, const std::optional<In2<double>>& colors) {
                    self.viewer.update_object_batch_colors(batch,
                        colors ? checked_colors(*colors)
                               : std::vector<std::array<double, 4>> { });
                },
                "batch"_a, "colors"_a,
                "Update an object batch's (count, 3|4) per-instance RGBA colors (None clears).")
            .def(
                "apply",
                [](PyViewer& self, const PyViewerUpdate& update) {
                    self.viewer.apply(update.value);
                },
                "update"_a,
                "Apply every change staged on a viz.Update and publish one resulting frame.")
            .def(
                "set_camera",
                [](PyViewer& self, const In1<double>& position, const In1<double>& target,
                    double fov) {
                    check_size(position, 3, "position");
                    check_size(target, 3, "target");
                    require_finite(position, "position");
                    require_finite(target, "target");
                    self.viewer.set_camera(
                        to_vec3(position, "position"), to_vec3(target, "target"), fov);
                },
                "position"_a, "target"_a, "fov"_a = 50.0,
                "Set the browser camera position, look-at target, and vertical FOV in degrees.")
            .def(
                "reset_camera", [](PyViewer& self) { self.viewer.reset_camera(); },
                "Reset the browser camera to fit the scene bounds.")
            .def(
                "screenshot",
                [](PyViewer& self, int width, int height, std::string format, double quality,
                    double timeout) {
                    articulus::viz::ScreenshotOptions opts;
                    opts.width = width;
                    opts.height = height;
                    opts.format = std::move(format);
                    opts.quality = quality;
                    opts.timeout_seconds = timeout;
                    std::vector<std::uint8_t> bytes;
                    {
                        nb::gil_scoped_release release;
                        bytes = self.viewer.screenshot(opts);
                    }
                    return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
                },
                nb::kw_only(), "width"_a = 0, "height"_a = 0, "format"_a = "png", "quality"_a = 0.92,
                "timeout"_a = 10.0,
                "Capture a screenshot from a connected browser tab and return encoded image bytes.")
            .def(
                "save_screenshot",
                [](PyViewer& self, const std::string& path, int width, int height,
                    std::string format, double quality, double timeout) {
                    articulus::viz::ScreenshotOptions opts;
                    opts.width = width;
                    opts.height = height;
                    opts.format = std::move(format);
                    opts.quality = quality;
                    opts.timeout_seconds = timeout;
                    nb::gil_scoped_release release;
                    self.viewer.save_screenshot(path, opts);
                },
                "path"_a, nb::kw_only(), "width"_a = 0, "height"_a = 0, "format"_a = "",
                "quality"_a = 0.92, "timeout"_a = 10.0,
                "Capture a screenshot from a connected browser tab and write it to `path`.")
            .def(
                "start_recording",
                [](PyViewer& self, int width, int height, int fps, int bitrate,
                    std::string mime_type, double timeout) {
                    articulus::viz::RecordingOptions opts;
                    opts.width = width;
                    opts.height = height;
                    opts.fps = fps;
                    opts.bitrate = bitrate;
                    opts.mime_type = std::move(mime_type);
                    opts.timeout_seconds = timeout;
                    nb::gil_scoped_release release;
                    self.viewer.start_recording(opts);
                },
                nb::kw_only(), "width"_a = 0, "height"_a = 0, "fps"_a = 30,
                "bitrate"_a = 8000000, "mime_type"_a = "", "timeout"_a = 10.0,
                "Start recording video in a connected browser tab.")
            .def(
                "stop_recording",
                [](PyViewer& self, double timeout) {
                    articulus::viz::RecordedVideo video;
                    {
                        nb::gil_scoped_release release;
                        video = self.viewer.stop_recording(timeout);
                    }
                    return PyRecordedVideo { std::move(video) };
                },
                nb::kw_only(), "timeout"_a = 30.0,
                "Stop the active video recording and return a RecordedVideo.")
            .def(
                "save_recording",
                [](PyViewer& self, const std::string& path, double timeout) {
                    nb::gil_scoped_release release;
                    return self.viewer.save_recording(path, timeout);
                },
                "path"_a, nb::kw_only(), "timeout"_a = 30.0,
                "Stop the active video recording, save it to `path`, and return its MIME type.")
            .def_prop_ro(
                "is_recording", [](const PyViewer& self) { return self.viewer.is_recording(); },
                "True while a programmatic video recording is active.")
            .def_prop_ro(
                "model_count", [](const PyViewer& self) { return self.viewer.model_count(); })
            .def_prop_ro(
                "object_count", [](const PyViewer& self) { return self.viewer.object_count(); })
            .def_prop_ro("model_batch_count",
                [](const PyViewer& self) { return self.viewer.model_batch_count(); })
            .def_prop_ro("object_batch_count",
                [](const PyViewer& self) { return self.viewer.object_batch_count(); })
            .def_prop_ro("port", [](PyViewer& self) { return self.viewer.port(); })
            .def_prop_ro("url", [](PyViewer& self) { return self.viewer.url(); })
            .def_prop_ro(
                "loaded_clients", [](const PyViewer& self) { return self.viewer.loaded_clients(); },
                "Currently connected tabs that have finished loading the meshes (the page shows a "
                "progress bar meanwhile).")
            .def(
                "wait_until_loaded",
                [](PyViewer& self, double timeout) {
                    nb::gil_scoped_release release;
                    return self.viewer.wait_until_loaded(timeout);
                },
                "timeout"_a = 60.0,
                "Block until every connected tab has loaded its meshes; False on timeout or when "
                "no tab is connected.")
            .def_prop_ro("connected_clients",
                [](const PyViewer& self) { return self.viewer.connected_clients(); });
    }

} // namespace articulus_py

NB_MODULE(_viz, m)
{
    namespace nb = nanobind;
    nb::module_::import_("articulus._core"); // the Model type lives there
    m.doc() = "Articulus browser viewer (optional).";
    articulus_py::bind_viz(m);
}
