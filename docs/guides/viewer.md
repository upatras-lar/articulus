# Viewer

A small web server inside your program: open the address it prints in a browser on the same machine, and
every update shows the new configuration. It shows one robot, or a scene of robots
and simple shapes, and never simulates anything itself. [Tutorial 11](../tutorials/13-viewer.md) is a
gentler start.

![The viewer showing the Go2 quadruped](../assets/viewer/go2.webp)

- **Python:** `articulus.viz`, in the wheels. It is `None` in a build without the viewer.
- **C++:** `articulus::viewer`, built with `-DARTICULUS_BUILD_VIEWER=ON`.
- **Precision:** the viewer takes a `float64` `Model` (call `model32.to_float64()` if you are working with a `Model32`).
- **No network needed:** the page and three.js 0.160.0 (MIT, installed as `LICENSE.three.js`) are
  embedded in the library.
- **Local only:** the server listens on `127.0.0.1` and answers only requests addressed to
  `127.0.0.1:<port>` or `localhost:<port>`. From another machine, forward the same port number:
  `ssh -L 8765:localhost:8765 robot-pc`.

## One robot

=== "Python"

    ```python
    viewer = arti.viz.Viewer(model, "go2.urdf", port=0)   # the URDF gives the meshes; 0: any free port
    print(viewer.url)                                    # open it in a browser
    viewer.update(q)
    viewer.update_poses(arti.forward_kinematics(model, q))   # or the body poses directly
    ```

=== "C++"

    ```cpp
    #include <articulus/viz/viewer.hpp>

    articulus::viz::ViewerOptions options;
    options.port = 0; // any free port
    articulus::viz::Viewer viewer(model, articulus::viz::load_urdf_visual_geometry("go2.urdf", model), options);
    std::printf("open %s\n", viewer.url().c_str());
    viewer.update(q);
    ```

- **`update(q)`** runs forward kinematics and sends the poses. It is cheap enough for every simulation
  step.
- **`update_poses`** takes one world pose per body: `(num_bodies, 4, 4)` in Python, `SE3` values in C++.
- **Collision geometry:** `load_urdf_collision_geometry` (C++), `collision=True` (Python).

## A scene

![Go2, the Panda arm, a box and a cylinder in one scene](../assets/viewer/multi-robot.webp){ width="560" }

=== "Python"

    ```python
    left = arti.viz.ModelInstance(go2, "go2.urdf", name="go2", pose=left_pose)        # 4x4 placements
    right = arti.viz.ModelInstance(panda, "panda.urdf", name="panda", pose=right_pose)
    box = arti.viz.SceneObject("obstacle", kind="box", size=np.array([0.5, 0.5, 0.3]),
                               pose=np.eye(4), color=np.array([0.9, 0.25, 0.05, 1.0]))
    viewer = arti.viz.Viewer([left, right], objects=[box], port=0)

    update = arti.viz.Update()                          # several changes, one message
    update.model(0, go2_q).model(1, panda_q).object_pose(0, box_pose)
    viewer.apply(update)
    ```

=== "C++"

    ```cpp
    articulus::viz::ViewerScene scene;
    scene.models.push_back({ "go2", go2, articulus::viz::load_urdf_visual_geometry("go2.urdf", go2), left_pose });
    scene.models.push_back({ "panda", panda, articulus::viz::load_urdf_visual_geometry("panda.urdf", panda), right_pose });
    articulus::viz::VisualShape box;
    box.kind = articulus::viz::ShapeKind::Box;
    box.box_size = { 0.5, 0.5, 0.3 };
    scene.objects.push_back({ "obstacle", articulus::SE3<double>::identity(), { box } });
    articulus::viz::Viewer viewer(std::move(scene), options);

    articulus::viz::Viewer::Update update; // several changes, one message
    update.model(0, go2_q).model(1, panda_q).object_pose(0, box_pose);
    viewer.apply(update);
    ```

| Update | Python | C++ |
|---|---|---|
| a model's configuration | `update_model(index, q)` | `update_model(index, q)` |
| a model's body poses | `update_model_poses(index, poses)` | `update_model_poses(index, poses)` |
| a model's placement | `update_model_pose(index, pose)` | `update_model_pose(index, pose)` |
| an object's pose | `update_object(index, pose)` | `update_object_pose(index, pose)` |
| several at once | `apply(Update().model(...).object_pose(...))` | `apply(update)` |

- **Indices** follow the order of the models and of the objects.
- **Shapes:** `box` (`size`), `cylinder` (`radius`, `length`), `cone` (`radius`, `length`), `sphere` (`radius`), and `mesh` (a `mesh`
  path and an optional `scale`). In C++ each `ViewerObject` holds a vector of shapes in its own frame; in
  Python each `SceneObject` holds one shape.
- **A scene of objects only** is valid: `arti.viz.Viewer([], objects=[...])`.

## Instanced batches

When visualizing many copies of the same robot (for example parallel SIMD/CUDA rollouts) or many identical
primitives, use a GPU-instanced batch. Each mesh is downloaded and parsed once, drawn with
`THREE.InstancedMesh` in one draw call per sub-mesh, and updated over compact binary WebSocket frames.

=== "Python"

    ```python
    # Shorthand: N instanced copies of one robot
    viewer = arti.viz.Viewer(model, "go2.urdf", count=64, poses=grid_poses, port=0)
    viewer.update_batch(q_batch)                 # (64, nq)
    viewer.update_batch_poses(body_poses_batch)  # or (64, num_bodies, 4, 4) directly

    # Combined scene with ModelBatch and ObjectBatch
    robots = arti.viz.ModelBatch(model, "go2.urdf", count=64, poses=grid_poses, colors=tints)
    boxes = arti.viz.ObjectBatch("markers", kind="box", count=64, size=np.array([0.1, 0.1, 0.1]),
                                 poses=box_poses, scales=box_scales, colors=box_colors)
    viewer = arti.viz.Viewer([], model_batches=[robots], object_batches=[boxes], port=0)
    viewer.apply(arti.viz.Update().model_batch(0, q_batch).object_batch_poses(0, box_poses))
    ```

=== "C++"

    ```cpp
    articulus::viz::Viewer viewer(model, visuals, /*batch_size=*/64, grid_poses, options);
    viewer.update_model_batch(0, q_batch.data()); // 64 * model.nq() doubles, robot-major

    // Or combine ViewerModelBatch and ViewerObjectBatch in a ViewerScene
    articulus::viz::ViewerScene scene;
    scene.model_batches.push_back({ "robots", model, visuals, 64, grid_poses, tints });
    scene.object_batches.push_back({ "markers", { box_shape }, 64, box_poses, box_scales, box_colors });
    articulus::viz::Viewer batch_viewer(std::move(scene), options);
    ```

## Screenshots, video recording, and camera

The viewer page includes a bottom-right toolbar to save screenshots (`PNG`/`JPEG`/`WebP`), record videos
directly from the WebGL canvas (`MediaRecorder` -> `.webm`/`.mp4`), choose resolution/FPS/bitrate, and
re-fit the camera. Captures read the WebGL canvas directly, so HUD overlays are excluded.

The same capabilities are available programmatically when a browser tab is connected:

=== "Python"

    ```python
    viewer.set_camera(np.array([4.0, -4.0, 2.8]), np.array([0.0, 0.0, 0.3]), fov=45.0)
    viewer.save_screenshot("frame.png", width=1280, height=720)
    png_bytes = viewer.screenshot(width=1280, height=720, format="png")

    viewer.start_recording(width=1280, height=720, fps=30, bitrate=8_000_000)
    for q_batch in rollout:
        viewer.update_batch(q_batch)
        time.sleep(1.0 / 30.0)
    mime = viewer.save_recording("rollout.webm")  # or video = viewer.stop_recording()
    ```

=== "C++"

    ```cpp
    viewer.set_camera({ 4.0, -4.0, 2.8 }, { 0.0, 0.0, 0.3 }, 45.0);
    articulus::viz::ScreenshotOptions shot;
    shot.width = 1280;
    shot.height = 720;
    viewer.save_screenshot("frame.png", shot);

    articulus::viz::RecordingOptions rec;
    rec.width = 1280;
    rec.height = 720;
    rec.fps = 30;
    viewer.start_recording(rec);
    // ... run simulation loop calling viewer.update(...) / viewer.update_model_batch(...) ...
    std::string mime = viewer.save_recording("rollout.webm");
    ```

- **No extra dependencies:** recording uses the browser's built-in `captureStream()` and `MediaRecorder`
  APIs (no FFmpeg or OpenCV required). Pass `mime_type="video/mp4"` to prefer MP4 where the browser
  supports it; `save_recording()` / `RecordedVideo.mime_type` reports the actual container produced.

### Headless capture (no display required)

To capture screenshots or videos from a script or remote machine without opening a visible browser window,
connect a headless Chromium tab (for example via Playwright):

```python
import time
import numpy as np
from playwright.sync_api import sync_playwright
import articulus as arti

viewer = arti.viz.Viewer(model, "go2.urdf", count=16, poses=grid_poses, port=0)

with sync_playwright() as p:
    browser = p.chromium.launch(
        headless=True,
        args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
    )
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    page.goto(viewer.url, wait_until="domcontentloaded")
    viewer.wait_until_loaded(60.0)

    viewer.set_camera(np.array([5.0, -5.0, 3.5]), np.array([0.0, 0.0, 0.25]), fov=42.0)
    viewer.update_batch(q_batch)
    viewer.save_screenshot("grid.png", width=1280, height=720)

    viewer.start_recording(width=1280, height=720, fps=30)
    for q_step in rollout:
        viewer.update_batch(q_step)
        time.sleep(1.0 / 30.0)
    viewer.save_recording("rollout.webm")
    browser.close()
```

On machines with a GPU and display/EGL, you can omit `--use-angle=swiftshader` for hardware-accelerated
WebGL rendering.

## Tabs and timing

- **Meshes load once.** A tab shows a progress bar while it loads them. `viewer.wait_until_loaded(timeout)`
  waits until every connected tab is ready, so a simulation starts with the robot visible. It returns
  `False` on timeout or with no tab.
- **`connected_clients` and `loaded_clients`** count the tabs.
- **Late tabs** get the latest state, so a tab opened later starts where the program is.
- **No tab, no network work.** `update` still runs forward kinematics and keeps the state.
- **Slow tabs** skip updates rather than slowing the program down.
- **Threads:** viewer calls synchronize with one another. Keep the `Viewer` alive while another thread uses
  it.

## Checks

- **Poses** must be finite, with one per body. A wrong count or a non-finite value raises `ValueError`
  (Python) or `std::invalid_argument` (C++).
- **Python inputs** of another dtype or layout are converted before the checks.

## Rendering

- **Caching:** mesh files are served with a cache key from their size and modification time, so unchanged
  meshes stay in the browser cache and an edited file is downloaded again.
- **Lighting:** key, fill and rim lights, a ground plane and soft shadows, so dark materials stay readable.
- **Colors:** glTF assets with only vertex colors (Talos) use the URDF material color instead.
- **Mimic joints:** robots with them (Panda, Talos) need `constrain_mimic_joints` or `allow_mimic_joints`
  to load ([Mimic joints](../concepts/mimic.md)).

**API reference:** [Python API](../reference/python/index.md), [`articulus::viz`](../reference/cpp/viz.md) (C++).
