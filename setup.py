"""Custom setup.py for building Fortran extensions with f2py."""

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy
import numpy.f2py
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import glob

# Whether this is a cross-compilation for Pyodide, which runs Python in a web browser. It
# is if run by `pyodide build`, as cibuildwheel does.
WASM = "wasm32" in sysconfig.get_platform()

# Set to True to compile with debug flags (gfortran only): no optimisation,
# strict bounds checking, backtraces. Set to False for optimised release build.
GFORTRAN_DEBUG = False

# Compiler flags - shared configuration
# -march defaults to a portable baseline (any Haswell-or-newer x86_64 CPU).
# Named "haswell" rather than the equivalent "x86-64-v3" level-name because
# the latter is only recognized by GCC >=11, and manylinux build containers
# (yum-installed gcc-gfortran) may still ship an older GCC.
# Override with EMBER_MARCH (e.g. "-march=native -mtune=native") for perf
# runs tuned to a specific machine, without having to repeat every other flag.
# The haswell baseline is x86_64-only; on arm64 (Apple Silicon macOS
# runners) there is no equivalent portable-baseline flag worth pinning, so
# default to nothing there rather than an invalid x86 flag.
_default_march = "-march=haswell" if platform.machine() in ("x86_64", "AMD64") else ""
GFORTRAN_MARCH = os.environ.get("EMBER_MARCH", _default_march)
# -fipa-pta deliberately omitted: verified a no-op on the current whole-program
# build (identical .text section with/without it, GCC 14.2), but in an isolated
# single-file compile it suppressed AVX2 vectorization of the residual face-flux
# loops (~20% slower), with no offsetting benefit found anywhere. Re-check if the
# toolchain or the _fortran/ file set changes substantially.
# -ffree-line-length-132 pinned explicitly: gfortran 14.2 silently stops
# enforcing the free-form 132-column limit under plain -Wall (a version-
# specific regression vs. gfortran 13), so an over-length line built clean
# here but failed CI's gfortran 13 with -Werror=line-truncation.
# --param=inline-unit-growth / large-function-growth: GCC's inline budgets are
# UNIT-level, and the defaults bound hard while the residual was in Fortran: its
# face helpers were simply not inlined. Lifting them was worth -53% serial,
# -36% at 16 ranks and -17% on a full timestep. This exact PAIR is the minimal set:
# it produces codegen bit-identical to lifting all four related budgets, and
# inline-unit-growth is necessary even though it was worth only 2.3% alone.
# Portable (no -march dependence), hence a default rather than opt-in.
# --param=vect-max-version-for-alias-checks: GCC will version a loop for
# vectorization when it cannot prove the accesses do not alias, but only up to
# this many runtime checks (default 10) -- past that it silently declines to
# vectorize at all, reporting only a bare "couldn't vectorize loop". A
# row loop of the viscous stress needed more than 10 while it was in Fortran:
# seven variable-size automatic row temps, which GCC lowers to pointers it
# cannot disambiguate from the dummy arrays, against five dummies. At 200 the
# loop vectorizes at 32 bytes. Found via the link-stage opt-report while gating
# the fused tau/q experiment; the limit is a vectorizer budget, not a
# correctness knob -- the checks it permits are still emitted and still run.
# NOTE the --param=X=Y spelling: f2py re-splits "--param X=Y" on the space.
GFORTRAN_FLAGS = " ".join(
    filter(
        None,
        [
            "-Ofast",
            GFORTRAN_MARCH,
            "-funroll-all-loops -finline-functions -finline-limit=10000"
            " --param early-inlining-insns=200 --param=inline-unit-growth=1000000"
            " --param=large-function-growth=1000000"
            " --param=vect-max-version-for-alias-checks=200 -flto -fwhole-program"
            " -fno-trapping-math -freciprocal-math -floop-nest-optimize"
            " -fvect-cost-model=unlimited -ffree-line-length-132 -Wall -Werror"
            " -Warray-temporaries -Wfatal-errors",
        ],
    )
)
# Appended verbatim to the gfortran flags. Used to test whether pinning
# GCC's UNIT-level inline budgets makes production codegen invariant to
# what else is in the build -- see bench/codegen_gauge.py.
GFORTRAN_FLAGS += " " + os.environ.get("EMBER_FFLAGS_EXTRA", "")

# OpenMP is on by default: the hot kernels are built multithreaded, with the
# thread count from OMP_NUM_THREADS as usual. EMBER_OPENMP=0 builds the serial
# code instead, where every !$omp directive and !$ sentinel line is a comment.
# At one thread the OpenMP build runs as fast as the serial one only because
# each threaded loop's body is a NOINLINE helper called from a thin parallel
# loop: written inline, GCC outlines the body into the region's function and
# loses what it knew about its arrays (omp_pool.f90). The link needs libgomp
# too, added in build_extension.
_OPENMP = os.environ.get("EMBER_OPENMP", "1").strip() not in ("", "0")
# -fno-split-loops: a tile walking k from c0-1 has guards like `k > c0` that
# GCC's loop splitting turns into two copies of the loop body, vectorised
# differently. Plane c0 then comes from the other copy than in the serial
# walk and rounds differently in the last bit, so the result would depend on
# where the k-chunks fall, i.e. on the thread count.
if _OPENMP:
    GFORTRAN_FLAGS += " -fopenmp -fno-split-loops"

# Profile-guided optimisation, opt-in via EMBER_PGO=generate|use.
#
# Deliberately NOT a default and never shippable: -fprofile-use needs a
# training run, which a manylinux wheel build cannot do. This is for HPC and
# local performance builds.
#
# The profile directory is absolute and OUTSIDE build/, which `make compile`
# wipes. Combined with the deterministic f2py scratch dir (see
# build_extension), that is what makes the .gcda from the generate build
# findable by the use build.
#
# Both stages need the flag: under -flto the real codegen happens in the LTO
# backend at link, so it goes into LDFLAGS as well -- same reason as
# EMBER_OPT_REPORT below.
_PGO = os.environ.get("EMBER_PGO", "").strip()
_PGO_DIR = os.path.abspath(os.environ.get("EMBER_PGO_DIR", ".pgo"))
if _PGO == "generate":
    _PGO_FLAGS = f"-fprofile-generate -fprofile-dir={_PGO_DIR} -fprofile-update=single"
elif _PGO == "use":
    # -Wno-missing-profile: -Werror is on, and any translation unit the
    # training run did not exercise would otherwise fail the build.
    _PGO_FLAGS = (
        f"-fprofile-use -fprofile-dir={_PGO_DIR} -fprofile-correction"
        " -Wno-missing-profile -Wno-coverage-mismatch"
    )
elif _PGO:
    raise RuntimeError(f"EMBER_PGO must be 'generate' or 'use', got {_PGO!r}")
else:
    _PGO_FLAGS = ""
if _PGO_FLAGS:
    os.makedirs(_PGO_DIR, exist_ok=True)
    GFORTRAN_FLAGS += " " + _PGO_FLAGS

# Set EMBER_OPT_REPORT=<path> to write the compiler's vectorization report
# there during the build. The flag is injected at LINK time (via LDFLAGS,
# which meson passes to the linker driver): under gfortran's -flto or
# ifort's -ipo, the real whole-program codegen happens in the LTO/IPO
# backend at link, so the link-stage report describes the code that
# actually runs, whereas a compile-stage report reflects discarded per-TU
# codegen and can flag spurious misses (see bench/README.md, Gate 1). The
# file is truncated at build start (gfortran's
# -fopt-info appends per LTRANS partition; ifort overwrites, but truncate
# unconditionally for consistent behaviour across compilers).
_OPT_REPORT = os.environ.get("EMBER_OPT_REPORT")
if _OPT_REPORT:
    _OPT_REPORT = os.path.abspath(_OPT_REPORT)
    open(_OPT_REPORT, "w").close()
GFORTRAN_DEBUG_FLAGS = "-O0 -g -fcheck=all -fbounds-check -fbacktrace -Wall -Werror -Warray-temporaries -Wfatal-errors"
# Intel flags: close equivalents of gfortran flags
INTEL_FLAGS = "-O3 -xHost -ipo -no-prec-div -fp-model fast=2 -funroll-loops -inline-forceinline -inline-factor=10000 -fast-transcendentals"


class F2PyExtension(Extension):
    """Custom extension class for f2py compilation."""

    def __init__(self, name, sourcedir):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = sourcedir


class F2PyBuildExt(build_ext):
    """Custom build_ext command for f2py compilation."""

    def strip_unicode_from_fortran(self, source_file):
        """Strip unicode characters from Fortran source file in place.

        Replaces all non-ASCII characters with spaces to avoid compiler issues.

        Parameters
        ----------
        source_file : str
            Path to the Fortran source file to clean
        """
        # Read the source file
        with open(source_file, "r", encoding="utf-8") as f:
            content = f.read()

        # Replace any non-ASCII characters with spaces
        cleaned_content = "".join(char if ord(char) < 128 else " " for char in content)

        # Only write if changes were made
        if cleaned_content != content:
            with open(source_file, "w", encoding="ascii") as f:
                f.write(cleaned_content)
            print(f"Stripped unicode characters from {source_file}")

    def build_extension(self, ext):
        if WASM:
            return self.build_wasm_extension(ext)
        if isinstance(ext, MeshExtension):
            return self.build_mesh_extension(ext)
        if isinstance(ext, CExtension):
            return self.build_c_extension(ext)
        if not isinstance(ext, F2PyExtension):
            return super().build_extension(ext)

        # Production sources: everything under src/ember/_fortran/, always.
        fortran_sources = glob.glob(
            os.path.join(os.path.abspath(ext.sourcedir), "*.f90")
        )
        fortran_sources.sort()

        if not fortran_sources:
            raise RuntimeError(f"No Fortran source files found in {ext.sourcedir}")

        # Strip unicode characters from all Fortran sources in place
        for source in fortran_sources:
            self.strip_unicode_from_fortran(source)

        # Get the output directory and ensure module name is just 'fortran'
        output_dir = Path(self.get_ext_fullpath(ext.name)).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        # Determine which compiler flags to use. EMBER_COMPILER selects the
        # toolchain; FC/CC/CXX are set here (not required from the caller)
        # so a serial build only needs this one variable.
        ember_compiler = os.environ.get("EMBER_COMPILER", "gfortran")
        if ember_compiler == "ifort":
            flags = INTEL_FLAGS
            os.environ.setdefault("FC", "ifort")
            os.environ.setdefault("CC", "icc")
            os.environ.setdefault("CXX", "icpc")
            if _OPT_REPORT:
                # Level 2 is deliberately pinned, not the max (5): at this
                # program's size, ifort 2022.1.0's IPO backend segfaults
                # (internal error, "multi-file optimization compilation")
                # generating the link-stage report at level 3 and above.
                # Level 2 still includes the "loop was not vectorized:
                # <reason>" remarks needed for diagnosis, just without the
                # extra dependence-chain detail level 5 would add.
                os.environ["LDFLAGS"] = (
                    os.environ.get("LDFLAGS", "")
                    + f" -qopt-report=2 -qopt-report-phase=vec,ipo"
                    f" -qopt-report-file={_OPT_REPORT}"
                ).strip()
        elif ember_compiler == "gfortran":
            flags = GFORTRAN_DEBUG_FLAGS if GFORTRAN_DEBUG else GFORTRAN_FLAGS
            if _PGO_FLAGS:
                # LTO does the real codegen at link, so the profile flags must
                # reach the linker driver as well as the compiler.
                os.environ["LDFLAGS"] = (
                    os.environ.get("LDFLAGS", "") + " " + _PGO_FLAGS
                ).strip()
            if _OPT_REPORT:
                os.environ["LDFLAGS"] = (
                    os.environ.get("LDFLAGS", "") + f" -fopt-info-vec-all={_OPT_REPORT}"
                ).strip()
        else:
            raise RuntimeError(
                f"Unknown EMBER_COMPILER '{ember_compiler}', expected "
                "'gfortran' or 'ifort'"
            )

        build_tmp = os.path.abspath(os.path.join("build", "f2py-tmp"))
        if os.path.isdir(build_tmp):
            shutil.rmtree(build_tmp)
        os.makedirs(build_tmp, exist_ok=True)

        # Build f2py command. Force the meson backend explicitly: on Python
        # versions that still ship stdlib distutils (<=3.11), f2py -c
        # otherwise defaults to the legacy distutils backend, which is
        # broken against modern setuptools (numpy.distutils' new_compiler()
        # call doesn't match setuptools' vendored Compiler.__init__ anymore).
        f2py_cmd = [
            sys.executable,
            "-m",
            "numpy.f2py",
            "-c",
            "--backend",
            "meson",
            # "--quiet",
            "-m",
            "fortran",  # Always use 'fortran' as module name
            f"--f90flags={flags}",
            # DETERMINISTIC build directory, in both senses that matter.
            #
            # cwd keeps .mod files out of the project root; --build-dir is the
            # one that matters for PGO. Without it f2py's meson backend calls
            # tempfile.mkdtemp() itself, so object files land in a fresh random
            # path every build -- and GCC mangles the OBJECT path into the
            # .gcda filename, so -fprofile-use can never find what
            # -fprofile-generate wrote. Passing it also makes f2py keep the
            # directory instead of deleting it (remove_build_dir = 0).
            #
            # Found the hard way: the first PGO attempt "worked", and only
            # -Werror=missing-profile (with the -Wno- suppression removed)
            # revealed that not one profile had been read.
            "--build-dir",
            os.path.join(build_tmp, "f2py"),
        ] + fortran_sources
        # OpenMP at link: libgomp, as a link argument of the extension alone.
        # NOT -fopenmp in LDFLAGS, which meson also hands the C compiler --
        # Apple clang rejects it outright. gfortran is the linker of a mixed
        # C/Fortran module and finds its own libgomp, and the OpenMP regions
        # are already expanded in the LTO objects (-fopenmp is in f90flags).
        if _OPENMP and ember_compiler == "gfortran":
            f2py_cmd.append("-lgomp")

        # Run f2py from the output directory, but with a clean environment
        # to avoid Python finding ember's collections.py instead of stdlib collections.
        # The issue is that ember has a collections.py that shadows the stdlib module.
        # We work around this by running from the project root, not the build dir.

        print(f"Running f2py command: {' '.join(f2py_cmd)}")
        print(f"Working directory: {build_tmp}")
        print(f"Output directory: {output_dir}")
        print(f"Source files found: {fortran_sources}")

        result = subprocess.run(f2py_cmd, capture_output=True, text=True, cwd=build_tmp)
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        if result.returncode != 0:
            raise RuntimeError(
                f"f2py compilation failed with return code {result.returncode}"
            )

        # Move the compiled extension to the correct location. Extension
        # module suffix is .so everywhere except Windows, where it's .pyd.
        so_patterns = ["fortran*.so", "fortran*.pyd"]
        so_files = [
            f
            for pattern in so_patterns
            for f in glob.glob(os.path.join(build_tmp, pattern))
        ]
        if not so_files:
            raise RuntimeError(
                f"f2py compilation succeeded but no {' or '.join(so_patterns)} found in "
                f"{os.getcwd()}. Check f2py output above."
            )
        for so_file in so_files:
            dest = output_dir / os.path.basename(so_file)
            shutil.move(so_file, dest)
            print(f"Moved {so_file} to {dest}")


class MeshExtension(Extension):
    """The mesher and wall distance kernels, built apart from the solver.

    A module of its own, `ember._meshfort`, so that the solver's whole-program
    build, whose codegen its inline budgets tie to everything in it, is not
    changed by them. Wrapped but for the routines only they call.
    """

    SOURCES = (
        "src/ember/_mesh/ohp_settle.f90",
        "src/ember/_mesh/ohp_polish.f90",
        "src/ember/_mesh/ohp_gap.f90",
        "src/ember/_mesh/wall_distance.f90",
    )
    INNER = ("winslow_sweeps", "space_wall", "even_corner", "stretch_lines")
    INNER += ("solve_ring", "near_line", "along")
    INNER += ("near_edge", "near_triangle")

    def __init__(self, name):
        Extension.__init__(self, name, sources=[])


def _build_mesh_extension(self, ext):
    """Build `ember._meshfort` with f2py from a signature of its kernels alone."""
    output_dir = Path(self.get_ext_fullpath(ext.name)).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    build_tmp = os.path.abspath(os.path.join("build", "f2py-mesh"))
    if os.path.isdir(build_tmp):
        shutil.rmtree(build_tmp)
    os.makedirs(build_tmp, exist_ok=True)
    sources = [os.path.abspath(s) for s in ext.SOURCES]
    for source in sources:
        self.strip_unicode_from_fortran(source)
    pyf = os.path.join(build_tmp, "_meshfort.pyf")
    flags = " ".join(
        filter(
            None,
            [
                "-O3",
                GFORTRAN_MARCH,
                "-funroll-loops -ffree-line-length-132",
                "-fopenmp" if _OPENMP else "",
            ],
        )
    )
    for cmd in (
        [sys.executable, "-m", "numpy.f2py", "-h", pyf, "-m", "_meshfort",
         *sources,
         "skip:", *ext.INNER, ":", "--overwrite-signature"],
        [sys.executable, "-m", "numpy.f2py", "-c", "--backend", "meson",
         "--build-dir", os.path.join(build_tmp, "f2py"),
         f"--f90flags={flags}", pyf] + sources + (["-lgomp"] if _OPENMP else []),
    ):
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=build_tmp)
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        if result.returncode != 0:
            raise RuntimeError(f"f2py failed with return code {result.returncode}")
    so_files = glob.glob(os.path.join(build_tmp, "_meshfort*.so")) + glob.glob(
        os.path.join(build_tmp, "_meshfort*.pyd")
    )
    if not so_files:
        raise RuntimeError("f2py built no _meshfort extension")
    for so_file in so_files:
        shutil.move(so_file, output_dir / os.path.basename(so_file))


F2PyBuildExt.build_mesh_extension = _build_mesh_extension


class CExtension(Extension):
    """Kernels in C with OpenMP, as a plain shared library.

    Called through ctypes, so it is no Python module, but named as one for setuptools
    to find. Apart from `ember.fortran` for the reason that `ember._meshfort` is.
    """

    X86 = ("x86_64", "AMD64")

    def __init__(self, name, source, fast_math=True):
        Extension.__init__(self, name, sources=[])
        self.source = source
        self.fast_math = fast_math

    @staticmethod
    def compiler():
        """The C compiler. On macOS gcc is clang, without OpenMP, so find the real one."""
        if sys.platform != "darwin":
            return "gcc"
        fortran = os.environ.get("FC", "gfortran")
        cmd = [fortran, "-dumpversion"]
        version = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return "gcc-" + version.stdout.split(".")[0].strip()


def _implicit_supported():
    """Whether this machine is one the implicit solver is written for and tested on."""
    if WASM:
        return True
    arm = ("arm64", "aarch64")
    machines = {"linux": CExtension.X86 + arm, "win32": CExtension.X86, "darwin": arm}
    return platform.machine() in machines.get(sys.platform, ())


def _build_c_extension(self, ext):
    """Compile with the C compiler alone."""
    output = Path(self.get_ext_fullpath(ext.name))
    output.parent.mkdir(parents=True, exist_ok=True)
    fast = ["-Ofast"] if ext.fast_math else ["-O3", "-fno-math-errno"]
    flags = [*fast, *GFORTRAN_MARCH.split()]
    if platform.machine() in ext.X86:
        # What the kernels are written for, whatever -march is
        flags += ["-mavx2", "-mfma", "-mf16c"]
    if sys.platform == "win32":
        # The stack is only aligned to 16 bytes there, and gcc may not allow for it
        flags += ["-Wa,-muse-unaligned-vector-move"]
    if sys.platform == "linux":
        flags += ["-Wl,-Bsymbolic"]
    flags += ["-fopenmp"] if _OPENMP else []
    cmd = [os.environ.get("EMBER_CC") or ext.compiler(), *flags, "-shared", "-fPIC"]
    cmd += ["-o", str(output), ext.source, "-lm"]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


F2PyBuildExt.build_c_extension = _build_c_extension


# WebAssembly, for Pyodide. One thread, and vectors of 128 bits. Emscripten compiles the C
# and links. The Fortran needs a Flang with that target, from tools/install_wasm_flang.sh,
# named by EMBER_WASM_FLANG if not on the path. f2py only writes its wrappers, as its own
# build cannot cross-compile with Flang.
#
# emcc is called by name: the CC of `pyodide build` is a wrapper that would export only
# the PyInit function, and what ctypes calls has none. So the flags of Pyodide's ABI, for
# exceptions and longjmp, are here too.
WASM_ABI = ["-fPIC", "-fwasm-exceptions", "-sSUPPORT_LONGJMP=wasm"]
WASM_CFLAGS = ["-O3", "-msimd128", *WASM_ABI]
WASM_FFLAGS = [
    *("--target=wasm32-unknown-emscripten", "-fPIC", "-O3", "-ffast-math"),
    # The driver has no flag for it. Without, the kernels are over three times slower
    *("-Xflang", "-target-feature", "-Xflang", "+simd128"),
]


def _build_wasm_extension(self, ext):
    """Build any of the extensions as a side module of Pyodide."""
    output = Path(self.get_ext_fullpath(ext.name)).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    name = ext.name.split(".")[-1]
    tmp = Path("build", "wasm", name).absolute()
    if tmp.is_dir():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    def run(*cmd):
        print(f"Running: {' '.join(map(str, cmd))}", flush=True)
        subprocess.run(cmd, check=True, cwd=tmp)

    link = ["emcc", "-O2", *WASM_ABI]
    if isinstance(ext, CExtension):
        source = Path(ext.source).absolute()
        fast = ["-ffast-math"] if ext.fast_math else []
        run("emcc", *WASM_CFLAGS, *fast, "-c", source, "-o", "kernels.o")
        # 1 to export all functions, for ctypes
        run(*link, "-sSIDE_MODULE=1", "kernels.o", "-o", output)
        return

    if isinstance(ext, MeshExtension):
        sources, skip = ext.SOURCES, ["skip:", *ext.INNER, ":"]
    else:
        sources, skip = sorted(glob.glob(os.path.join(ext.sourcedir, "*.f90"))), []
    sources = [Path(s).absolute() for s in sources]
    for source in sources:
        self.strip_unicode_from_fortran(source)
    f2py = [sys.executable, "-m", "numpy.f2py"]
    run(*f2py, "-h", f"{name}.pyf", "-m", name, *sources, *skip)
    run(*f2py, f"{name}.pyf")

    flang = os.environ.get("EMBER_WASM_FLANG", "flang")
    # A module before what uses it, the wrappers of f2py last
    sources.sort(key=lambda s: "\nmodule " not in s.read_text())
    for source in [*sources, *tmp.glob("*-f2pywrappers*.f*")]:
        run(flang, *WASM_FFLAGS, "-c", source, "-o", f"{source.stem}.o")

    config = sysconfig.get_config_var
    include = [f"-I{numpy.get_include()}", f"-I{numpy.f2py.get_include()}"]
    include += [f"-I{config('INCLUDEPY')}"]
    runtime = Path("src/ember/_wasm/flang_runtime.c").absolute()
    fortranobject = Path(numpy.f2py.get_include(), "fortranobject.c")
    for source in (tmp / f"{name}module.c", fortranobject, runtime):
        run("emcc", *WASM_CFLAGS, *include, "-c", source, "-o", f"{source.stem}.o")
    objects = sorted(tmp.glob("*.o"))
    export = f"-sEXPORTED_FUNCTIONS=_PyInit_{name}"
    run(*link, "-sSIDE_MODULE=2", export, *objects, "-o", output)


F2PyBuildExt.build_wasm_extension = _build_wasm_extension


def build_extensions():
    """Configure the extensions to build."""
    return [
        F2PyExtension("ember.fortran", sourcedir="src/ember/_fortran"),
        MeshExtension("ember._meshfort"),
        CExtension("ember._march_kernels", "src/ember/_march_c/march.c"),
        CExtension("ember._visc_kernels", "src/ember/_visc_c/visc.c"),
        CExtension(
            "ember._cells_kernels", "src/ember/_cells_c/cells.c", fast_math=False
        ),
        CExtension(
            "ember._transport_kernels",
            "src/ember/_transport_c/transport.c",
            fast_math=False,
        ),
        *(
            [CExtension("ember._implicit_kernels", "src/ember/_implicit_c/implicit.c")]
            if _implicit_supported()
            else []
        ),
        # Elsewhere pykdtree is a dependency. It is compiled without -ffast-math itself
        *(
            [
                CExtension(
                    "ember._kdtree_kernels",
                    "src/ember/_kdtree_c/_kdtree_core.c",
                    fast_math=False,
                )
            ]
            if WASM
            else []
        ),
    ]


if __name__ == "__main__":
    setup(
        ext_modules=build_extensions(),
        cmdclass={"build_ext": F2PyBuildExt},
        zip_safe=False,
    )
