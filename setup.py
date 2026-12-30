"""Custom setup.py for building Fortran extensions with f2py."""

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import glob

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
# UNIT-level, and at this program's size the defaults bind hard -- set_residual's
# face helpers were simply not being inlined. Lifting them is worth -53% serial,
# -36% at 16 ranks and -17% on a full timestep, with the goldens unregenerated
# (see bench/README.md, "Adopted: pin GCC's unit-level inline budgets"). This
# exact PAIR is the minimal set:
# it produces codegen bit-identical to lifting all four related budgets, and
# inline-unit-growth is necessary even though it is worth only 2.3% alone.
# Portable (no -march dependence), hence a default rather than opt-in.
# --param=vect-max-version-for-alias-checks: GCC will version a loop for
# vectorization when it cannot prove the accesses do not alias, but only up to
# this many runtime checks (default 10) -- past that it silently declines to
# vectorize at all, reporting only a bare "couldn't vectorize loop". set_tau_q_soa's
# stage-2 row loop (tau, mu_turb and q, a full-volume loop) needs more than 10:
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


# ---------------------------------------------------------------------------
# Benchmark-only Fortran sources, under bench/subroutines/ (NOT under
# src/ember/_fortran/, so the production glob below never sees them).
#
# These implement A/B variants of production kernels (see bench/README.md)
# and nothing in src/ember/ calls them. They are EXCLUDED from the build by
# default, for two reasons:
#
#   1. They are dead code in a shipped wheel.
#   2. They change production's codegen. The build is -flto -fwhole-program,
#      and GCC's inline budgets (inline-unit-growth, large-unit-insns,
#      large-function-growth) are UNIT-level: growing the program grows the
#      absolute inlining budget and silently changes decisions for functions
#      that did not change. Measured: set_residual's inlined body went from
#      9,177 to 10,759 instructions, and its scalar divide count from 50 to
#      70, purely because unrelated arms were added to the same build.
#
# EMBER_BENCH_KERNELS selects which to build back in:
#     (unset)                          production only -- the shipped build
#     EMBER_BENCH_KERNELS=irs_jacobi   production plus residual_irs_jacobi.f90
#     EMBER_BENCH_KERNELS=irs_jacobi,irs_dirs
#     EMBER_BENCH_KERNELS=all          everything under bench/subroutines/
#
# Module dependencies between kernels are resolved automatically: asking for
# one file pulls in any other bench/subroutines/ file whose module it uses.
#
# Nothing here is a curated list: any file placed in bench/subroutines/ is
# automatically selectable by name (see BENCH_SUBROUTINES_DIR below) and
# automatically excluded from the default build simply by living outside
# src/ember/_fortran/. There is no allow/deny list to keep in sync.
BENCH_SUBROUTINES_DIR = "bench/subroutines"


def select_bench_kernels():
    """Which bench/subroutines/*.f90 files EMBER_BENCH_KERNELS asks for, if any."""
    wanted = os.environ.get("EMBER_BENCH_KERNELS", "").strip()
    if not wanted:
        return []

    all_sources = glob.glob(
        os.path.join(os.path.abspath(BENCH_SUBROUTINES_DIR), "*.f90")
    )
    by_name = {os.path.basename(s): s for s in all_sources}
    if wanted == "all":
        return all_sources

    extra = set()
    for tok in (t.strip() for t in wanted.split(",") if t.strip()):
        for cand in (tok, f"{tok}.f90", f"residual_{tok}.f90"):
            if cand in by_name:
                extra.add(cand)
                break
        else:
            raise RuntimeError(
                f"EMBER_BENCH_KERNELS: unknown kernel {tok!r}. Known: "
                + ", ".join(sorted(by_name))
            )

    # Close over `use` dependencies among the bench/subroutines files.
    def modules(path):
        txt = open(path).read()
        return (
            set(m.lower() for m in re.findall(r"(?im)^\s*module\s+(\w+)\s*$", txt)),
            set(m.lower() for m in re.findall(r"(?im)^\s*use\s+(\w+)", txt)),
        )

    owner = {}
    for name, path in by_name.items():
        for m in modules(path)[0]:
            owner[m] = name
    pending = list(extra)
    while pending:
        _, needs = modules(by_name[pending.pop()])
        for m in needs:
            dep = owner.get(m)
            if dep and dep not in extra:
                extra.add(dep)
                pending.append(dep)

    return sorted(by_name[n] for n in extra)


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
        if isinstance(ext, MeshExtension):
            return self.build_mesh_extension(ext)
        if isinstance(ext, ImplicitExtension):
            return self.build_implicit_extension(ext)
        if not isinstance(ext, F2PyExtension):
            return super().build_extension(ext)

        # Production sources: everything under src/ember/_fortran/, always.
        fortran_sources = glob.glob(
            os.path.join(os.path.abspath(ext.sourcedir), "*.f90")
        )
        # C kernels alongside (residual_tile.c).
        c_sources = glob.glob(os.path.join(os.path.abspath(ext.sourcedir), "*.c"))

        # Benchmark-only kernels from bench/subroutines/ are excluded unless
        # EMBER_BENCH_KERNELS asks for them: they are dead code in production
        # AND they perturb production's codegen through whole-program inline
        # budgets. See select_bench_kernels().
        fortran_sources += select_bench_kernels()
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
        ] + fortran_sources + c_sources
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


class ImplicitExtension(Extension):
    """The linear equations of the implicit solver, as a plain shared library.

    Called through ctypes, so it is no Python module, but named as one for setuptools
    to find. Apart from `ember.fortran` for the reason that `ember._meshfort` is.
    """

    SOURCE = "src/ember/_implicit_c/implicit.c"
    X86 = ("x86_64", "AMD64")
    ARM = ("arm64", "aarch64")

    def __init__(self, name):
        Extension.__init__(self, name, sources=[])

    @staticmethod
    def supported():
        """Whether this machine is one it is written for and tested on."""
        machines = {
            "linux": ImplicitExtension.X86 + ImplicitExtension.ARM,
            "win32": ImplicitExtension.X86,
            "darwin": ImplicitExtension.ARM,
        }
        return platform.machine() in machines.get(sys.platform, ())

    @staticmethod
    def compiler():
        """The C compiler. On macOS gcc is clang, without OpenMP, so find the real one."""
        if sys.platform != "darwin":
            return "gcc"
        fortran = os.environ.get("FC", "gfortran")
        cmd = [fortran, "-dumpversion"]
        version = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return "gcc-" + version.stdout.split(".")[0].strip()


def _build_implicit_extension(self, ext):
    """Compile the kernels of the implicit solver with the C compiler alone."""
    output = Path(self.get_ext_fullpath(ext.name))
    output.parent.mkdir(parents=True, exist_ok=True)
    flags = ["-Ofast", *GFORTRAN_MARCH.split()]
    if platform.machine() in ext.X86:
        # What its intrinsics need, whatever -march is
        flags += ["-mavx2", "-mfma", "-mf16c"]
    if sys.platform == "win32":
        # The stack is only aligned to 16 bytes there, and gcc may not allow for it
        flags += ["-Wa,-muse-unaligned-vector-move"]
    if sys.platform == "linux":
        flags += ["-Wl,-Bsymbolic"]
    flags += ["-fopenmp"] if _OPENMP else []
    cmd = [os.environ.get("EMBER_CC") or ext.compiler(), *flags, "-shared", "-fPIC"]
    cmd += ["-o", str(output), ext.SOURCE, "-lm"]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


F2PyBuildExt.build_implicit_extension = _build_implicit_extension


def build_extensions():
    """Configure the extensions to build."""
    return [
        F2PyExtension("ember.fortran", sourcedir="src/ember/_fortran"),
        MeshExtension("ember._meshfort"),
        *(
            [ImplicitExtension("ember._implicit_kernels")]
            if ImplicitExtension.supported()
            else []
        ),
    ]


if __name__ == "__main__":
    setup(
        ext_modules=build_extensions(),
        cmdclass={"build_ext": F2PyBuildExt},
        zip_safe=False,
    )
