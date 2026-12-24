<p align="center">
  <img src="https://raw.githubusercontent.com/upatras-lar/articulus/master/docs/assets/articulus_logo.png" alt="Articulus Dynamics" width="680">
</p>

<p align="center">
  <a href="https://pypi.org/project/articulus/"><img src="https://img.shields.io/pypi/v/articulus" alt="PyPI"></a>
  <a href="https://github.com/upatras-lar/articulus/actions/workflows/ci.yml"><img src="https://github.com/upatras-lar/articulus/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/upatras-lar/articulus/actions/workflows/docs.yml"><img src="https://github.com/upatras-lar/articulus/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
  <a href="https://github.com/upatras-lar/articulus/blob/master/LICENSE"><img src="https://img.shields.io/badge/License-BSD_3--Clause-blue.svg" alt="License: BSD 3-Clause"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python 3.10+">
</p>

<p align="center">
  <a href="https://lar.upatras.gr/articulus/">Docs</a> ·
  <a href="https://lar.upatras.gr/articulus/getting-started/quickstart/">Quickstart</a> ·
  <a href="https://lar.upatras.gr/articulus/benchmarks/">Benchmarks</a> ·
  <a href="https://youtu.be/jFX26gHlG_Y">Video</a> ·
  <a href="https://arxiv.org/abs/2612.38728">Paper</a> ·
  <a href="https://lar.upatras.gr/articulus/articulus_math.pdf">Math PDF</a> ·
  <a href="https://lar.upatras.gr/articulus/articulus_implementation.pdf">Implementation PDF</a>
</p>

**Fast, dependency-light rigid-body kinematics, dynamics, contacts, and closed-form analytical
derivatives — from one robot on CPU to packed-SIMD batches and massively parallel CUDA, with
native PyTorch and JAX (XLA FFI) integrations.**

## Highlights

- **One core, three backends.** Scalar CPU (`articulus`), packed AVX2 SIMD batches
  (`articulus.batch`), and multi-regime CUDA (`articulus.cuda`) share the same C++17 core and
  robot-major layout, in `float64` (`Model`) and `float32` (`Model32`), with no per-robot kernel
  compilation.
- **Full rigid-body & contact suite.** Forward kinematics, frame/body/CoM Jacobians and time
  derivatives, Lie-group manifold ops (`SO(3)`, `SE(2)`, `SE(3)`), RNEA, ABA, CRBA, inverse mass
  matrix and mass products, Coriolis, energies, centroidal dynamics, mimic joints everywhere
  (including ABA), point/wrench contacts, constrained ABA, impulse dynamics, and joint
  armature/damping/friction.
- **Analytical derivatives everywhere.** Closed-form dense Jacobians, forward-mode JVPs (single- and
  multi-tangent), and matrix-free reverse-mode VJPs across every backend — including inertial,
  body-placement, gravity, and joint-dynamics parameter derivatives and Log-Cholesky SPD inertias.
- **First-class PyTorch & JAX support.** Differentiable `articulus.torch` autograd ops and
  `articulus.jax` native XLA FFI custom calls (`jit`, `vmap`, `jvp`, `vjp`, `grad`, `jacfwd`,
  `lax.scan`), with per-robot physical parameters for domain randomization on CPU SIMD and CUDA.
- **Batteries included.** Built-in URDF and MuJoCo XML (MJCF) loaders and an embedded 3D browser
  viewer (`articulus.viz`) with no external runtime dependencies beyond NumPy.

## Installation

Prebuilt wheels on PyPI (Linux x86-64 with AVX2, CPython 3.10–3.14):

```sh
pip install articulus                        # CPU: scalar, SIMD batches, URDF/MJCF, viewer, PyTorch & JAX FFI bindings
pip install "articulus[cuda13]"              # + articulus.cuda & CUDA XLA FFI, CUDA 13 (NVIDIA driver 580+)
pip install "articulus[cuda12]"              # + articulus.cuda & CUDA XLA FFI, CUDA 12 (NVIDIA driver 525+)
```

The base `articulus` wheel already includes `articulus.torch` and `articulus.jax` (with CPU XLA FFI
handlers compiled in), and the CUDA plugin wheels include the CUDA XLA FFI handlers. Neither
PyTorch nor JAX is installed by default or imported by `import articulus`:

- If you already have PyTorch or JAX (`>= 0.4.35`) installed, plain `pip install articulus` (or
  `pip install "articulus[cuda13]"` / `"articulus[cuda12]"` for GPU) works out of the box.
- Otherwise, install your ML framework alongside Articulus:

```sh
pip install torch                            # for articulus.torch
pip install "articulus[jax]"                 # convenience extra: same wheel + CPU jax>=0.4.35
pip install "articulus[cuda13]" "jax[cuda13]" # CUDA 13 + GPU JAX (or cuda12)
```

The CUDA plugin wheels target Ampere, Ada, Hopper, and Blackwell GPUs (compute capability 8.0+) and
require no CUDA toolkit; older GPUs require a source build with `ARTICULUS_BUILD_CUDA=ON`. See the
[Installation guide](https://lar.upatras.gr/articulus/getting-started/installation/) for C++
packages and build options.

## Quick start

### Scalar & SIMD batch (NumPy)

```python
import numpy as np
import articulus as arti
import articulus.batch as batch

model = arti.load_urdf("go2.urdf", free_floating_base=True)  # float64 Model (or Model32)
q = arti.random_configuration(model, seed=0)
v, a = np.zeros(model.nv), np.zeros(model.nv)

tau = arti.rnea(model, q, v, a)                                  # inverse dynamics
ddq = arti.aba(model, q, v, tau)                                 # forward dynamics
M   = arti.crba(model, q)                                        # (nv, nv) mass matrix
J   = arti.frame_jacobian(model, q, model.frame_index("FL_foot"))  # (6, nv), [angular; linear]
ddq, tau_bar, q_bar, v_bar = arti.aba_vjp(model, q, v, tau, ddq) # analytical VJP of 0.5 * ||ddq||^2

# Packed-SIMD batch evaluation on multiple CPU threads: robot-major (batch, dim)
ws = batch.BatchWorkspace(model, 256, threads=4)
Q = np.stack([arti.random_configuration(model, seed=i) for i in range(256)], axis=0)
tau_batch = batch.rnea(ws, Q, np.zeros((256, model.nv)), np.zeros((256, model.nv)))
```

### Differentiable dynamics in PyTorch (`articulus.torch`)

```python
import torch
import articulus as arti
import articulus.torch as at

model = arti.load_urdf("panda.urdf")
q = torch.zeros(256, model.nq, dtype=torch.float64, requires_grad=True)  # CPU or CUDA tensors
v = torch.zeros(256, model.nv, dtype=torch.float64)
tau = torch.ones(256, model.nv, dtype=torch.float64, requires_grad=True)

a = at.aba(model, q, v, tau)
(0.5 * a.square().sum()).backward()  # q.grad and tau.grad from the analytical VJP
```

### Compiled differentiable dynamics in JAX (`articulus.jax`, XLA FFI)

```python
import jax
import jax.numpy as jnp
import articulus as arti
import articulus.jax as aj

model = arti.load_urdf("panda.urdf")
q = jnp.zeros((256, model.nq))
v = jnp.zeros((256, model.nv))
tau = jnp.ones((256, model.nv))

# Native XLA FFI on CPU SIMD or CUDA; composes with jit, vmap, jvp, grad, and lax.scan
loss = lambda q, v, tau: 0.5 * jnp.sum(aj.aba(model, q, v, tau) ** 2)
dq, dv, dtau = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(q, v, tau)
```

## Documentation

- [Quickstart](https://lar.upatras.gr/articulus/getting-started/quickstart/) and
  [Tutorials](https://lar.upatras.gr/articulus/tutorials/) (Python, PyTorch, JAX, CUDA, C++)
- [Topic guides](https://lar.upatras.gr/articulus/guides/)
  ([Python](https://lar.upatras.gr/articulus/guides/python/),
  [CUDA](https://lar.upatras.gr/articulus/guides/cuda/),
  [PyTorch](https://lar.upatras.gr/articulus/guides/pytorch/),
  [JAX](https://lar.upatras.gr/articulus/guides/jax/),
  [Viewer](https://lar.upatras.gr/articulus/guides/viewer/))
- [Differentiation coverage](https://lar.upatras.gr/articulus/differentiation/coverage/),
  [Guided examples](https://lar.upatras.gr/articulus/examples/), and
  [Benchmarks](https://lar.upatras.gr/articulus/benchmarks/)
- [Python API reference](https://lar.upatras.gr/articulus/reference/python/)
- [Mathematics & Algorithms PDF](https://lar.upatras.gr/articulus/articulus_math.pdf) and
  [Implementation Guide PDF](https://lar.upatras.gr/articulus/articulus_implementation.pdf)

## Building from source

```sh
pip install .                     # scikit-build-core; fetches TinyXML2/SLEEF if missing
pip install . -Ccmake.define.ARTICULUS_BUILD_CUDA=ON  # also build articulus.cuda in-package
```

For offline builds against prebuilt static dependencies or CMake development builds, see
[Building from source](https://lar.upatras.gr/articulus/getting-started/installation/#building-from-source).

## Citing

If you use Articulus in your work, please cite the accompanying paper and/or software:

```bibtex
@misc{chatzilygeroudis2026analytical,
  author        = {Chatzilygeroudis, Konstantinos},
  title         = {{Analytical Differentiation of Rigid-Body Dynamics: A Tutorial with Articulus}},
  year          = {2026},
  eprint        = {2612.38728},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.38728}
}

@misc{chatzilygeroudis2026articulus,
  author       = {Chatzilygeroudis, Konstantinos},
  title        = {{Articulus Dynamics: A Dependency-Light Rigid-Body Dynamics Library for Scalar CPU, SIMD, and CUDA}},
  year         = {2026},
  howpublished = {\url{https://github.com/upatras-lar/articulus}},
  note         = {Software}
}
```

## License

Released under the [BSD 3-Clause License](https://github.com/upatras-lar/articulus/blob/master/LICENSE).
Developed at the [Laboratory of Automation and Robotics (LAR)](https://lar.upatras.gr/),
University of Patras.

<p align="center">
  <img src="https://raw.githubusercontent.com/upatras-lar/articulus/master/docs/assets/articulus_logo_small.png" alt="Articulus logo mark" height="80">
</p>
