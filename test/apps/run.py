#!/usr/bin/env python3
"""Check jforce with whole programs: build each program for the host and for
jforce, run both and compare the numbers they print.

  run.py                   all programs of small/
  run.py apps              all applications (see APPS)
  run.py gaps              small/gaps/: programs that are known to fail
  run.py if_stores swm     the named programs or applications

An application is copied from speeddaemon/test-apps. One without target
directives gets them from patches/<name>.patch. Everything is built in $JFORCE_APPS_WORK
(default /tmp/$USER/jforce-apps).

  --gpu        use the CUDA plugin instead of the CPU plugin
  --lib FILE   libjit-code-executor.so (default jforce/build)
  -j N         programs to run at the same time (default 4, with --gpu 1,
               because XLA reserves most of the GPU memory)
"""
import argparse, array, getpass, math, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LLVM = ROOT / 'deps/llvm-project/build'
MPI = Path(os.environ.get('MPI_HOME', Path.home() / 'opt/openmpi-5.0.2/install'))
WORK = Path(os.environ.get('JFORCE_APPS_WORK', f'/tmp/{getpass.getuser()}/jforce-apps'))
OMP = LLVM / 'runtimes/runtimes-bins/openmp/runtime/src'
MPI_FLAGS = [f'-I{MPI}/include', f'-I{MPI}/lib', f'-L{MPI}/lib', '-lmpi_usempif08',
             '-lmpi_usempi_ignore_tkr', '-lmpi_mpifh', '-lmpi', f'-Wl,-rpath,{MPI}/lib']

PRK_FLAGS = ['-DRADIUS=2', '-DSTAR', '-DGPU_SCHEDULE=', '-DPRKVERSION="2020"']

# dir:    the directory of test-apps to copy
# src:    Fortran files (patterns); they are compiled in the order of their USEs
# c:      C files, compiled with cc -O2 -fPIC and cflags
# out:    the file with the results (default: standard output)
# pick:   only compare the lines that match
# expect: the program checks itself, look for this text instead
# cwd, args, env, stdin: how to run it
# edit:   (file, pattern, replacement): choose a small problem
APPS = {
    'seismic_cpml_2d': dict(dir='seismic_cpml', out='dump.bin',
                            src=['seismic_CPML_2D_isotropic_second_order.f90'],
                            edit=[('seismic_CPML_2D_isotropic_second_order.f90', 'NSTEP = 2000', 'NSTEP = 300')]),
    'seismic_cpml_3d': dict(dir='seismic_cpml', out='dump.bin',
                            src=['seismic_CPML_3D_isotropic_MPI_OpenMP.f90'],
                            edit=[('seismic_CPML_3D_isotropic_MPI_OpenMP.f90', a, b) for a, b in (
                                ('NX = 101', 'NX = 42'), ('NY = 641', 'NY = 60'), ('NZ = 640', 'NZ = 48'),
                                ('NSTEP = 2500', 'NSTEP = 60'))]),
    'himeno': dict(dir='himeno', src=['himenoBMTxp.f90'], stdin='XS\n', pick='Gosa', tol=1e-4,
                   edit=[('himenoBMTxp.f90', r'nn=int\(.*\)', 'nn=20')]),
    'babelstream': dict(dir='BabelStream/src/fortran', args=['--arraysize', '4096', '--numtimes', '5'],
                        src=['BabelStreamTypes.F90', 'OpenMPTargetStream.F90', 'main.F90'],
                        flags=['-DUSE_OPENMPTARGET', '-DVERSION_STRING=5.0'], expect='Triad'),
    'prk_nstream': dict(dir='Kernels/FORTRAN', src=['prk_mod.F90', 'nstream-openmp-target.F90'], flags=PRK_FLAGS,
                        args=['5', '10000'], expect='Solution validate'),
    # without tiling: tiles have a min() in their bounds
    'prk_stencil': dict(dir='Kernels/FORTRAN', src=['prk_mod.F90', 'stencil-openmp-target.F90'], flags=PRK_FLAGS,
                        args=['5', '60', '60'], expect='Solution validates'),
    'nemo_tra_adv': dict(dir='PSycloneBench/benchmarks/nemo/tracer_advection/compute_in_subroutine',
                         src=['dl_timer_stub.f90', 'tra_adv_compute.F90', 'tra_adv_driver.F90'],
                         env=dict(JPI='24', JPJ='18', JPK='12', IT='5'), pick='Checksum'),
    'nemolite2d': dict(dir='PSycloneBench/benchmarks/nemo/nemolite2d/original',
                       src=['stubs.f90', 'nemolite2d.f90'], pick=r'^ +-?0\.\d+E',
                       edit=[('namelist', r'jpiglo *= *\d+', 'jpiglo = 26'), ('namelist', r'jpjglo *= *\d+', 'jpjglo = 20'),
                             ('namelist', r'nitend *= *\d+', 'nitend = 12')]),
    'swm': dict(dir='SWM/swm_fortran', src=['common/params.F90', 'fortran_OpenACC/*.F90'],
                flags=['-fdefault-real-8'], out='p.bin',
                edit=[('common/params.F90', a, b) for a, b in (
                    (': M = 256', ': M = 32'), (': N = 256', ': N = 32'), ('ITMAX = 4000', 'ITMAX = 20'),
                    ('VAL_OUT = .false.', 'VAL_OUT = .true.'))]),
    'tealeaf': dict(dir='TeaLeaf_ref', src=['*.f90', 'kernels/*.f90'], c=['timer_c.c'],
                    flags=MPI_FLAGS, out='tea.out', pick='^ step:',
                    edit=[('tea.in', 'x_cells=1000', 'x_cells=30'), ('tea.in', 'y_cells=1000', 'y_cells=24'),
                          ('tea.in', 'end_step=10', 'end_step=2'), ('tea.in', 'tl_use_ppcg', 'tl_use_cg')]),
    'cloverleaf': dict(dir='CloverLeaf_OpenMP4', src=['*.f90'], c=['*_c.c'], flags=MPI_FLAGS,
                       out='clover.out', expect='This test is considered PASSED'),
    'nekbone': dict(dir='Nekbone', cwd='test/example1', c=['src/jl/%s.c' % f for f in (
                        'gs sort sarray_transfer sarray_sort gs_local crystal comm tensor '
                        'fail fcrystal sleep').split()],
                    cflags=['-std=gnu99', '-DMPI', f'-I{MPI}/include', '-DPREFIX=jl_', '-DUNDERSCORE',
                            '-DGLOBAL_LONG_LONG', '-DLONGINT8', '-DPTRSIZE8'],
                    src=['src/%s.f' % f for f in (
                        'cg_omp cg driver math mxm_wrapper prox_dssum prox_setup semhat speclib '
                        'delay_dum hsmg_dum mxm_std comm_mpi dgemm_stub').split()],
                    flags=['-fdefault-real-8', '-DMPI', '-DUNDERSCORE', '-DGLOBAL_LONG_LONG',
                           '-DLONGINT8', '-Itest/example1', *MPI_FLAGS], pick='cg:|sum x', tol=1e-8),
    'miniweather': dict(dir='miniWeather/fortran', src=['pnetcdf_stub.f90', 'miniWeather_mpi_openmp45.F90'],
                        flags=['-D_NX=96', '-D_NZ=48', '-D_SIM_TIME=20', '-D_OUT_FREQ=-1',
                               '-D_DATA_SPEC=DATA_SPEC_THERMAL', *MPI_FLAGS], pick='d_te', tol=1e-8),
    'rimp2': dict(dir='rimp2', src=['source/rimp2_energy_whole_KERN.f90'],
                  flags=['-DJFORCE', '-DNOMPI'], args=['benz.kern', '4'], expect='Passed'),
}


def use_order(files):
    """The files in an order where every module is compiled before its USEs."""
    text = {f: f.read_text(errors='replace') for f in files}
    module = {m.lower(): f for f, s in text.items()
              for m in re.findall(r'^\s*module\s+(\w+)\s*$', s, re.M | re.I)}
    order = []

    def visit(f):
        if f in order:
            return
        for name in re.findall(r'^\s*use\s*(?:,\s*\w+\s*::)?\s*(\w+)', text[f], re.M | re.I):
            if module.get(name.lower(), f) != f:
                visit(module[name.lower()])
        order.append(f)
    for f in files:
        visit(f)
    return order


def call(cmd, log, **kw):
    with open(log, 'w') as f:
        return subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, **kw).returncode


def build(d, app, offload):
    objs = []
    for f in [f for p in app.get('c', []) for f in sorted(d.glob(p))]:
        objs.append(f.with_suffix('.o'))
        if call(['cc', '-O2', '-fPIC', '-w', *app.get('cflags', []), '-c', f, '-o', objs[-1]], d / 'build.log'):
            return False
    src = use_order([f for p in app['src'] for f in sorted(d.glob(p))])
    cmd = [LLVM / 'bin/flang', '-cpp', *app.get('flags', []), *src, *objs, '-o', 'exe',
           f'-L{LLVM}/lib', f'-L{LLVM}/lib/x86_64-unknown-linux-gnu']
    if offload:
        cmd += ['-O3', '-fopenmp', '-fopenmp-version=60', '-fopenmp-targets=x86_64-pc-linux-gnu',
                '--offload-arch=native', f'-I{OMP}', f'-L{OMP}', '-lomptarget', '-mmlir', '--jit-workdistribute']
    else:
        cmd += ['-O2']
    return call(cmd, d / 'build.log', cwd=d) == 0


def run(d, app, offload, args):
    env = dict(os.environ, **app.get('env', {}))
    env['LD_LIBRARY_PATH'] = f'{LLVM}/lib:{LLVM}/lib/x86_64-unknown-linux-gnu:{OMP}:{ROOT}/deps/cuda-libs'
    if offload:
        plugin = 'pjrt_c_api_gpu_plugin.cuda.so' if args.gpu else 'pjrt_c_api_cpu_plugin.so'
        env.update(LD_PRELOAD=str(args.lib), PJRT_PLUGIN_PATH=f'{ROOT}/deps/pjrt-plugins/{plugin}',
                   JFORCE_TARGET_DEVICE='CUDA' if args.gpu else 'CPU', OMP_NUM_THREADS='4',
                   OMP_TARGET_OFFLOAD='MANDATORY')  # an error, not a silent fallback to the host
        env.setdefault('CUDA_VISIBLE_DEVICES', '0')
        env.setdefault('XLA_FLAGS', '--xla_gpu_unsafe_fallback_to_driver_on_ptxas_not_found=true')
    with open(d / 'stdout', 'w') as out, open(d / 'stderr', 'w') as err:
        try:
            return subprocess.run([d / 'exe', *app.get('args', [])], cwd=d / app.get('cwd', '.'), env=env, stdout=out,
                                  stderr=err, input=app.get('stdin', ''), text=True, timeout=args.timeout).returncode
        except subprocess.TimeoutExpired:
            return 'timeout'


def numbers(d, app):
    f = d / app.get('cwd', '.') / app['out'] if 'out' in app else d / 'stdout'
    if f.suffix == '.bin':
        return array.array('f' if app.get('real') == 4 else 'd', f.read_bytes())
    lines = [l for l in f.read_text().splitlines() if re.search(app.get('pick', ''), l)]
    return [float(x.upper().replace('D', 'E')) for l in lines
            for x in re.findall(r'[-+]?(?:\d*\.\d+(?:[EeDd][-+]?\d+)?|NaN|Infinity)', l)]


def reason(d):
    """The line of the log that says why the program failed."""
    for name in ('stderr', 'build.log'):
        text = (d / name).read_text(errors='replace') if (d / name).exists() else ''
        found = re.findall(r'^.*(?:Assertion|UNREACHABLE|Unexpected Type|not supported|supported|cannot raise|donate|'
                           r'failed to legalize|operand cannot be used|expects region|not flattened|Segmentation|'
                           r'LLVM ERROR|\[Error\]).*$', text, re.M)
        if found:
            return re.sub(r'\S*/', '', found[-1])[:200]
    return ''


def prepare(d, name, edit):
    """Patch and edit the copy of an application in d."""
    patch = HERE / 'patches' / f'{name}.patch'
    if patch.exists():
        with open(patch) as p:
            if call(['patch', '-p1'], d / 'patch.log', cwd=d, stdin=p):
                return f'FAILED: the patch does not apply, see {d}/patch.log'
    for file, pattern, replacement in edit:
        text, count = re.subn(pattern, replacement, (d / file).read_text())
        if count == 0:
            return f'FAILED: {pattern} is not in {file}'
        (d / file).write_text(text)
    return ''


def check(name, args):
    app = APPS.get(name)
    if app is None:
        src = next(HERE.glob(f'small/**/{name}.f90'), None)
        if src is None:
            return name, f'unknown program, one of: {" ".join(APPS)} or a file of small/'
        # "! flags: ..." in a program: more options for flang
        app = dict(src=[src.name], flags=' '.join(re.findall(r'^! flags: (.*)', src.read_text(), re.M)).split())
    result = {}
    for kind in ('host', 'jforce'):
        if kind == 'host' and 'expect' in app:
            continue
        d = WORK / name / kind
        shutil.rmtree(d, ignore_errors=True)
        if name in APPS:
            shutil.copytree(ROOT / 'test-apps' / app['dir'], d, ignore=shutil.ignore_patterns('.git'))
            error = prepare(d, name, app.get('edit', []))
            if error:
                return name, error
        else:
            d.mkdir(parents=True)
            shutil.copy(src, d)
        if not build(d, app, kind == 'jforce'):
            return name, f'FAILED: {kind} build: {reason(d)}'
        rc = run(d, app, kind == 'jforce', args)
        if rc != 0:
            return name, f'FAILED: {kind} run, exit code {rc}: {reason(d)}'
        if 'expect' in app:
            f = d / app.get('out', 'stdout')
            return name, 'ok (checks itself)' if app['expect'] in f.read_text() else f'WRONG, see {f}'
        result[kind] = numbers(d, app)
    a, b = result['host'], result['jforce']
    if not a or len(a) != len(b):
        return name, f'WRONG: {len(a)} numbers on the host, {len(b)} with jforce'
    largest = max(abs(x) for x in a) or 1
    error = max((abs(x - y) if math.isfinite(y) else math.inf) for x, y in zip(a, b)) / largest
    return name, f'{"ok" if error <= app.get("tol", 1e-10) else "WRONG"}: {len(a)} numbers, error {error:.1e}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('names', nargs='*')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--lib', type=Path, default=ROOT / 'jforce/build/libjit-code-executor.so')
    p.add_argument('--timeout', type=int, default=300)
    p.add_argument('-j', type=int)
    args = p.parse_args()
    small, gaps = ([f.stem for f in sorted((HERE / 'small').glob(g))] for g in ('*.f90', 'gaps/*.f90'))
    names = [m for n in args.names or ['small'] for m in dict(small=small, gaps=gaps, apps=list(APPS)).get(n, [n])]
    failed = 0
    with ThreadPoolExecutor(args.j or (1 if args.gpu else 4)) as pool:
        for name, result in pool.map(lambda n: check(n, args), names):
            print(f'{name:22s} {result}', flush=True)
            failed += not result.startswith('ok')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
