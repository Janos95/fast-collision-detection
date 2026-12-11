"""Build the isolated Windows CUDA budget experiment in an x64 VS developer shell."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess

BENCH = Path('bench/rigid_deformable')
BASE = '1d821319b432b59658d416e776c43335f6d63a63dfead8a67541dd4c09e20994'
PATCHED = '946e49a2542fba0e23bd7ca754e2ba5d8aba9a16bf30d1da847cb131e323fcc9'


def check_source(path, expected):
    if sha256(path.read_text(encoding='utf8').encode()).hexdigest() != expected:
        raise ValueError(f'Unexpected source revision in {path}')


def run(args, log):
    with log.open('w') as output:
        subprocess.run(list(map(str, args)), stdout=output, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', default='sm_86')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--out', default='budget-repro')
    options = parser.parse_args()
    if not options.out.replace('-', '').isalnum():
        parser.error('Use a new directory name containing letters, digits or dashes')
    out = Path('.build') / options.out
    base = Path('cuda/src/bvh8.cu')
    check_source(base, BASE)
    out.mkdir(parents=True, exist_ok=False)
    variant = out/'bvh8.cu'
    variant.write_text(base.read_text(encoding='utf8'), encoding='utf8', newline='\n')
    patch = (BENCH/'critical_first.patch').read_text(encoding='utf8').encode()
    subprocess.run(['git', 'apply', '--unidiff-zero', '--directory='+out.as_posix(), '-'],
                   input=patch, check=True)
    check_source(variant, PATCHED)

    include = ['-Iinclude', '-Icuda/include', '-Icore/include', '-Icore/src',
               '-ISources/FastCollision/Resources', '-Icuda/src', '-I'+BENCH.as_posix()]
    nvcc = ['nvcc', '-std=c++17', '-O3', '--use_fast_math', '-arch='+options.arch,
            '--cudart', 'shared', '-allow-unsupported-compiler', '-Xcompiler', '/O2 /MD /EHsc', *include]
    sources = {name: Path('core/src')/(name+'.cpp') for name in
               ('collision_mesh', 'fcd_core', 'meshlet_build')}
    for name in ('grid_hash', 'st_knn', 'meshlet_knn', 'bvh8', 'fast_collision_engine'):
        sources[name] = Path('cuda/src')/(name+'.cu')
    common = list(sources)
    sources.update(priority=variant, wider=sources['fast_collision_engine'])

    def build(name):
        defs = ['-DFCD_BVH_TOP_K=8'] if name == 'wider' else []
        run([*nvcc, *defs, '-c', sources[name], '-o', out/(name+'.obj')], out/(name+'.log'))

    with ThreadPoolExecutor(max_workers=options.jobs) as workers:
        list(workers.map(build, sources))
    for tag, replacements in [('global4', {}), ('global8', {'fast_collision_engine':'wider'}),
                              ('critical4', {'bvh8':'priority'})]:
        objects = [out/(replacements.get(key,key)+'.obj') for key in common]
        run([*nvcc, '-Xlinker', '/DEF:cuda/src/fast_collision_cuda.def', '-shared',
             *objects, '-o', out/(tag+'.dll')], out/(tag+'.log'))
    for name in ('budget', 'sphere', 'grasp'):
        run(['cl', '/nologo', '/std:c++17', '/O2', '/MD', '/EHsc', *include, BENCH/(name+'.cpp'),
             sources['collision_mesh'], '/Fo'+str(out)+'\\', '/Fe'+str(out/(name+'.exe'))],
            out/(name+'.log'))
    print('Built', out)


if __name__ == '__main__':
    main()
