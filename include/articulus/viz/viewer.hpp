#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/transform.hpp>
#include <articulus/viz/geometry.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace articulus::viz
{

    /** One named robot/model instance in a ViewerScene.
     *
     * The model is copied into the viewer, so the source Model may be changed
     * or destroyed afterwards.
     */
    struct ViewerModel
    {
        std::string name { "model" };
        Model<double> model;
        std::vector<BodyVisuals> visuals;
        SE3<double> pose { SE3<double>::identity() };
    };

    /** One independent object in a ViewerScene.
     *
     * Shapes are expressed in the object's local frame and `pose` places that
     * frame in world coordinates.
     */
    struct ViewerObject
    {
        std::string name { "object" };
        SE3<double> pose { SE3<double>::identity() };
        std::vector<VisualShape> shapes;
    };

    /** A homogeneous batch of robot instances rendered via GPU instancing.
     *
     * All `count` instances share one model topology and one set of visual
     * meshes. The browser loads each mesh once and draws all `count` instances
     * with `THREE.InstancedMesh`, and pose updates travel over compact binary
     * WebSocket frames.
     */
    struct ViewerModelBatch
    {
        std::string name { "model_batch" };
        Model<double> model;
        std::vector<BodyVisuals> visuals;
        std::size_t count { 1 };
        /** Optional world placement per instance (empty = all identity, else `count` entries). */
        std::vector<SE3<double>> poses;
        /** Optional per-instance RGBA tint multipliers in [0, 1] (empty = none, else `count`). */
        std::vector<std::array<double, 4>> colors;
    };

    /** A homogeneous batch of independent scene objects rendered via GPU instancing.
     *
     * All `count` instances share `shapes` (in object-local coordinates) and are
     * placed independently by `poses`, with optional per-instance `scales` and
     * `colors`.
     */
    struct ViewerObjectBatch
    {
        std::string name { "object_batch" };
        std::vector<VisualShape> shapes;
        std::size_t count { 1 };
        /** Optional world pose per instance (empty = all identity, else `count` entries). */
        std::vector<SE3<double>> poses;
        /** Optional per-instance local scale (empty = all (1, 1, 1), else `count` entries). */
        std::vector<Vec3<double>> scales;
        /** Optional per-instance RGBA colors in [0, 1] (empty = use shape color, else `count`). */
        std::vector<std::array<double, 4>> colors;
    };

    /**
     * A collection of robot instances, independent scene objects, and
     * GPU-instanced model/object batches.
     *
     * A scene may contain only objects or batches; single-model update methods
     * then have no valid model index to update.
     */
    struct ViewerScene
    {
        std::vector<ViewerModel> models;
        std::vector<ViewerObject> objects;
        std::vector<ViewerModelBatch> model_batches;
        std::vector<ViewerObjectBatch> object_batches;
    };

    /** Options controlling the embedded viewer server and browser launch. */
    struct ViewerOptions
    {
        /** 0 asks the OS for an ephemeral free port. */
        int port { 8765 };

        /** Best-effort launch of the viewer URL in the system browser. */
        bool open_browser { false };

        /**
         * Path of the `viewer.html` page to serve; a `logo.png` next to it is
         * served too. Empty uses the page embedded in the library.
         */
        std::string frontend_path;
    };

    /** Options controlling programmatic screenshot capture from a connected browser tab. */
    struct ScreenshotOptions
    {
        /** Output width in pixels (0 = current viewport width; must be paired with `height`). */
        int width { 0 };
        /** Output height in pixels (0 = current viewport height; must be paired with `width`). */
        int height { 0 };
        /** Image format: `"png"`, `"jpeg"`, or `"webp"` (empty in `save_screenshot` infers from
         *  the output filename extension). */
        std::string format { "png" };
        /** Compression quality in `(0, 1]` for `"jpeg"` and `"webp"`. */
        double quality { 0.92 };
        /** Maximum time in seconds to wait for the browser to render and upload the image. */
        double timeout_seconds { 10.0 };
    };

    /** Options controlling programmatic video recording in a connected browser tab. */
    struct RecordingOptions
    {
        /** Output width in pixels (0 = current viewport width; must be paired with `height`). */
        int width { 0 };
        /** Output height in pixels (0 = current viewport height; must be paired with `width`). */
        int height { 0 };
        /** Target capture frame rate in `(0, 240]`. */
        int fps { 30 };
        /** Target video bitrate in bits per second. */
        int bitrate { 8'000'000 };
        /** Preferred MediaRecorder MIME type (e.g. `"video/webm"`, `"video/mp4"`).
         *  Empty selects the browser's best supported format automatically. */
        std::string mime_type;
        /** Maximum time in seconds to wait for the browser to confirm recording started. */
        double timeout_seconds { 10.0 };
    };

    /** Encoded video bytes returned by `Viewer::stop_recording()`. */
    struct RecordedVideo
    {
        std::vector<std::uint8_t> data;
        std::string mime_type;
    };

    /**
     * A live, browser-based 3D view of model forward kinematics.
     *
     * The viewer owns its copied scene and serves it over an embedded
     * HTTP/WebSocket server. It is intended as a development/debugging tool,
     * not as part of the dependency-free core. It is built only when
     * `ARTICULUS_BUILD_VIEWER` is enabled. Viewer operations synchronize with
     * one another; the object must remain alive while they are called.
     */
    class Viewer
    {
    public:
        /**
         * Construct a viewer for one model.
         *
         * `visuals` describes the static scene sent to every browser tab that
         * connects. Bodies with no entry (or an empty shape list) render as a
         * small axis triad.
         */
        Viewer(const Model<double>& model, std::vector<BodyVisuals> visuals,
            ViewerOptions options = { });

        /**
         * Construct a viewer for a homogeneous GPU-instanced batch of one model.
         *
         * `instance_poses`, when non-empty, must have `batch_size` world
         * placements; otherwise every instance uses the identity placement.
         */
        Viewer(const Model<double>& model, std::vector<BodyVisuals> visuals, std::size_t batch_size,
            std::vector<SE3<double>> instance_poses = { }, ViewerOptions options = { });

        /** Construct a viewer from multiple model instances, objects, and instanced batches. */
        explicit Viewer(ViewerScene scene, ViewerOptions options = { });
        ~Viewer();

        Viewer(const Viewer&) = delete;
        Viewer& operator=(const Viewer&) = delete;

        /**
         * Run forward kinematics for `q` and publish the resulting body poses.
         *
         * `q` must contain the selected model's `nq()` entries. The latest
         * state is retained even when no browser is connected; a slow tab's
         * pending frame is replaced rather than queued.
         */
        void update(const double* q);

        /**
         * Publish already-computed world-frame body poses.
         *
         * `body_poses` must contain `model.num_bodies()` entries in Model body
         * order. This avoids running forward kinematics again.
         */
        void update_poses(const std::vector<SE3<double>>& body_poses);

        /** Update one model from its generalized configuration. */
        void update_model(std::size_t model, const double* q);

        /** Update one model from world-frame body poses. */
        void update_model_poses(std::size_t model, const std::vector<SE3<double>>& body_poses);

        /** Move one complete model instance in world coordinates. */
        void update_model_pose(std::size_t model, const SE3<double>& pose);

        /** Move one independent scene object in world coordinates. */
        void update_object_pose(std::size_t object, const SE3<double>& pose);

        /**
         * Update all `count` instances of a model batch from robot-major
         * generalized configurations `q` (`count * model.nq()` entries).
         */
        void update_model_batch(std::size_t batch, const double* q);

        /**
         * Update all `count` instances of a model batch from robot-major
         * body poses (`count * model.num_bodies()` entries).
         */
        void update_model_batch_poses(
            std::size_t batch, const std::vector<SE3<double>>& body_poses);

        /** Update the world placements of all `count` instances of a model batch. */
        void update_model_batch_instance_poses(
            std::size_t batch, const std::vector<SE3<double>>& instance_poses);

        /** Update the per-instance RGBA tint colors of a model batch (or empty to clear). */
        void update_model_batch_colors(
            std::size_t batch, const std::vector<std::array<double, 4>>& colors);

        /** Update the world poses of all `count` instances of an object batch. */
        void update_object_batch_poses(std::size_t batch, const std::vector<SE3<double>>& poses);

        /** Update the per-instance local scales of an object batch (or empty to reset to 1). */
        void update_object_batch_scales(std::size_t batch, const std::vector<Vec3<double>>& scales);

        /** Update the per-instance RGBA colors of an object batch (or empty to clear). */
        void update_object_batch_colors(
            std::size_t batch, const std::vector<std::array<double, 4>>& colors);

        /**
         * A batch of scene changes staged with the chaining methods below and
         * applied together by Viewer::apply().
         *
         * Calling update_model()/update_model_pose()/update_object_pose() etc.
         * repeatedly for one logical frame runs forward kinematics and
         * (re)serializes and broadcasts the whole scene once per call. Staging
         * the same changes on an Update and applying it once does all of that
         * a single time instead. If a model or model batch has both a
         * configuration and direct body poses staged, the body poses win
         * (applied after configurations run forward kinematics).
         */
        class Update
        {
        public:
            /** Stage a configuration update for one model. */
            Update& model(std::size_t model, std::vector<double> q);

            /** Stage a world-frame body pose update for one model. */
            Update& model_poses(std::size_t model, std::vector<SE3<double>> body_poses);

            /** Stage a world pose update for one whole model instance. */
            Update& model_pose(std::size_t model, const SE3<double>& pose);

            /** Stage a world pose update for one independent scene object. */
            Update& object_pose(std::size_t object, const SE3<double>& pose);

            /** Stage a robot-major configuration update (`count * nq`) for a model batch. */
            Update& model_batch(std::size_t batch, std::vector<double> q);

            /** Stage a robot-major body pose update (`count * num_bodies`) for a model batch. */
            Update& model_batch_poses(std::size_t batch, std::vector<SE3<double>> body_poses);

            /** Stage world placement updates (`count` entries) for a model batch. */
            Update& model_batch_instance_poses(
                std::size_t batch, std::vector<SE3<double>> instance_poses);

            /** Stage per-instance RGBA tint updates for a model batch (empty clears tint). */
            Update& model_batch_colors(
                std::size_t batch, std::vector<std::array<double, 4>> colors);

            /** Stage world pose updates (`count` entries) for an object batch. */
            Update& object_batch_poses(std::size_t batch, std::vector<SE3<double>> poses);

            /** Stage per-instance scale updates for an object batch (empty resets to 1). */
            Update& object_batch_scales(std::size_t batch, std::vector<Vec3<double>> scales);

            /** Stage per-instance RGBA color updates for an object batch (empty clears). */
            Update& object_batch_colors(
                std::size_t batch, std::vector<std::array<double, 4>> colors);

        private:
            friend class Viewer;
            struct Configuration
            {
                std::size_t model;
                std::vector<double> q;
            };
            struct BodyPoses
            {
                std::size_t model;
                std::vector<SE3<double>> body_poses;
            };
            struct IndexedPose
            {
                std::size_t index;
                SE3<double> pose;
            };
            struct IndexedPoses
            {
                std::size_t index;
                std::vector<SE3<double>> poses;
            };
            struct IndexedScales
            {
                std::size_t index;
                std::vector<Vec3<double>> scales;
            };
            struct IndexedColors
            {
                std::size_t index;
                std::vector<std::array<double, 4>> colors;
            };

            std::vector<Configuration> configurations_;
            std::vector<BodyPoses> body_poses_;
            std::vector<IndexedPose> model_poses_;
            std::vector<IndexedPose> object_poses_;
            std::vector<Configuration> model_batch_configurations_;
            std::vector<BodyPoses> model_batch_body_poses_;
            std::vector<IndexedPoses> model_batch_instance_poses_;
            std::vector<IndexedColors> model_batch_colors_;
            std::vector<IndexedPoses> object_batch_poses_;
            std::vector<IndexedScales> object_batch_scales_;
            std::vector<IndexedColors> object_batch_colors_;
        };

        /** Apply every change staged on `update` and publish one resulting frame. */
        void apply(const Update& update);

        /** Set the camera position, look-at target, and vertical field of view (degrees). */
        void set_camera(
            const Vec3<double>& position, const Vec3<double>& target, double fov_degrees = 50.0);

        /** Reset the camera to auto-fit the current scene bounds. */
        void reset_camera();

        /**
         * Capture a screenshot from a connected browser tab and return the
         * encoded image bytes (`png`, `jpeg`, or `webp`).
         */
        std::vector<std::uint8_t> screenshot(const ScreenshotOptions& options = { });

        /**
         * Capture a screenshot from a connected browser tab and write it to
         * `output_path`. When `options.format` is empty, the format is inferred
         * from `output_path`'s extension (`.png`, `.jpg`/`.jpeg`, `.webp`).
         */
        void save_screenshot(
            const std::string& output_path, const ScreenshotOptions& options = { });

        /**
         * Start recording video in a connected browser tab. Blocks briefly until
         * the tab confirms that `MediaRecorder` has started.
         */
        void start_recording(const RecordingOptions& options = { });

        /**
         * Stop the active video recording and return the encoded video bytes
         * and container MIME type.
         */
        RecordedVideo stop_recording(double timeout_seconds = 30.0);

        /**
         * Stop the active video recording, write the encoded bytes to
         * `output_path`, and return the recorded MIME type.
         */
        std::string save_recording(
            const std::string& output_path, double timeout_seconds = 30.0);

        /** Return true if a programmatic video recording is currently active. */
        bool is_recording() const;

        /** Return the number of single model instances in the scene. */
        std::size_t model_count() const;

        /** Return the number of independent objects in the scene. */
        std::size_t object_count() const;

        /** Return the number of GPU-instanced model batches in the scene. */
        std::size_t model_batch_count() const;

        /** Return the number of GPU-instanced object batches in the scene. */
        std::size_t object_batch_count() const;

        /**
         * Return the number of currently connected tabs that reported loading
         * their scene assets.
         */
        int loaded_clients() const;

        /**
         * Wait until every currently connected tab reports its scene loaded.
         * Returns false on timeout or when no tab is connected by then.
         */
        bool wait_until_loaded(double timeout_seconds) const;

        /** Return the TCP port served by this viewer. */
        int port() const;

        /** Return the number of currently connected browser tabs. */
        int connected_clients() const;

        /** Return the loopback URL served by this viewer. */
        std::string url() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace articulus::viz
