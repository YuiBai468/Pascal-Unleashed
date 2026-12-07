"""Build a standalone, allowlisted v2 source bundle."""
import argparse
import os
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / 'pascal-unleashed-v2'
PREFIX = 'Pascal-Unleashed-v2.0.0'
TEXT = {'.py', '.cu', '.h', '.c', '.cpp', '.cs', '.md', '.txt', '.ps1', '.json'}
DOCS = (
    'README.md', 'INSTALL.md', 'API.md', 'BENCHMARKS.md',
    'COMPATIBILITY.md', 'CHANGELOG.md', 'RESEARCH.md', 'ROADMAP.md', 'LICENSE',
)
PROJECT_FILES = (
    'build.ps1', 'build_kernels.py', 'package_release.py',
    'include/pascal_unleashed.h', 'native/pascal_unleashed.c', 'native/runtime.cu',
    'panel/Panel.cs', 'panel/Setup.cs', 'python/bootstrap/sitecustomize.py',
    'python/pascal_unleashed/__init__.py', 'python/pascal_unleashed/torch.py',
    'native/assets/book-r13-c3.02.npz', 'native/assets/affine-g64-r14.npz',
    'native/assets/affine-correction-b6-r13.npz', 'tools/public_bundle.py',
    'tools/sdk_example.c', 'tools/sdk_cpp_example.cpp', 'tools/check_4096.py',
    'tools/verify.py', 'tools/test_install.ps1', 'tools/app_smoke.py',
)
STAGE6 = (
    'plane_sm61.cu', 'packed_layout.cu', 'normal_slide.cu', 'slide_line_large.cu',
    'clip_ar2.cu', 'clip_csr.cu', 'clip_tail_tile.cu', 'dense08.cu',
    'bench.py', 'cuda.py', 'rgs.py', 'plane_gpu.py', 'plane_lattice.py',
    'frontier.py', 'layout_scan.py', 'research.py', 'slide_gpu.py', 'fp64_reference.py',
    'hyperplane_cpu.py', 'end_to_end.py', 'try_20t.py', 'pipeline.py',
    'results/asymmetric-stage10-3p45.npz', 'results/folded-lane-0.npz',
)
V2 = (
    'weighted_dp4a.cu', 'weighted_affine_groups.cu', 'weighted_affine_digit.cu',
    'weighted_affine_seed.cu', 'weighted_affine_tail.cu',
    'weighted_native_fixed_regression.py', 'weighted_native_stream_regression.py',
    'fast4096_native_regression.py',
)
BENCHMARKS = (
    'fast-final-verified-20261207-134945.json', 'fast-final-extended-20261207-134945.json',
    'v2.0.0-slow-4096.json', 'v2.0.0-slow-4096-extra.json',
    'fast-final-native-timed-20261207-134809.json', 'fast-final-slow-regression-20261207-134945.json',
    'fast-final-sdk-20261207-134945.json',
)
VERIFICATION = (
    'installation.json', 'panel-probe.json', 'panel-benchmark-fast.json',
    'panel-benchmark-slow.json', 'panel-application.json',
)
PATTERNS = (
    (re.compile(r'(?i)GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}'), 'GPU-REPLACE-WITH-LOCAL-UUID'),
    (re.compile(r'(?i)(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{20,})'), '<redacted-token>'),
    (re.compile(r'''(?i)[A-Z]:(?:\\+|/)(?:Users|gpt|Python\d+|Work)(?:(?:\\+|/)[^\s"'<>|,;\)\]}]*)*'''), '<local-path>'),
    (re.compile(r'\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b'), '<local-address>'),
)


def copy(stage, source, relative=None):
    destination = stage / (relative or source.relative_to(ROOT))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix in TEXT or source.name == 'LICENSE':
        original = source.read_bytes()
        content = original.decode('utf-8-sig')
        scrubbed = content
        for pattern, placeholder in PATTERNS:
            scrubbed = pattern.sub(placeholder, scrubbed)
        username = os.getenv('USERNAME', '')
        if len(username) >= 3:
            scrubbed = re.sub(re.escape(username), '<local-user>', scrubbed, flags=re.IGNORECASE)
        destination.write_bytes(original if scrubbed == content else scrubbed.encode('utf-8'))
    else:
        shutil.copyfile(source, destination)


def check(stage, paths):
    for path in paths:
        if path.suffix not in TEXT and path.name != 'LICENSE':
            continue
        content = path.read_text(encoding='utf-8-sig')
        if any(pattern.search(content) for pattern, _ in PATTERNS):
            raise ValueError(f'Sensitive content in {path.relative_to(stage)}')
        if path.suffix == '.md':
            for url in re.findall(r'\]\(([^)\s]+)\)', content):
                if '://' in url or url.startswith('#'):
                    continue
                resolved = (path.parent / url.partition('#')[0]).resolve()
                if not resolved.is_relative_to(stage) or not resolved.exists():
                    raise ValueError(f'Missing link in {path.relative_to(stage)}: {url}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, type=Path)
    parser.add_argument('--zip', required=True, type=Path)
    parser.add_argument('--verification-dir', type=Path, default=ROOT / 'release/v2/verification')
    args = parser.parse_args()
    stage = args.stage.resolve()
    archive_path = args.zip.resolve()
    if archive_path.is_relative_to(stage):
        parser.error('Place the archive outside the source directory')
    stage.mkdir(parents=True)
    for name in (*DOCS, *PROJECT_FILES):
        copy(stage, PROJECT / name)
    work = ROOT / 'work'
    stage6 = work / 'pascal_stage6_v2'
    if not stage6.is_dir():
        stage6 = work / 'pascal_stage6'
    for name in STAGE6:
        copy(stage, stage6 / name, Path('work/pascal_stage6_v2') / name)
    for folder, names in (('anima_p40', ('anima_gemm.cu', 'model_tail.cu')), ('pascal_v2', V2)):
        for name in names:
            copy(stage, work / folder / name)
    for name in BENCHMARKS:
        copy(stage, ROOT / 'outputs/pascal-v2' / name)
    if args.verification_dir.is_dir():
        for name in VERIFICATION:
            copy(stage, args.verification_dir / name, Path('verification/v2.0.0') / name)
    intro = (stage / PROJECT.name / 'README.md').read_text(encoding='utf-8')
    for name in DOCS:
        intro = intro.replace(f']({name})', f']({PROJECT.name}/{name})')
    intro += '\n[v1.0.0 历史发行版](https://github.com/YuiBai468/Pascal-Unleashed/releases/tag/v1.0.0)\n'
    (stage / 'README.md').write_text(intro, encoding='utf-8')
    shutil.copyfile(PROJECT / 'LICENSE', stage / 'LICENSE')
    (stage / '.gitignore').write_text('release/\n**/build/\n**/__pycache__/\n*.pyc\n', encoding='ascii')
    paths = sorted(path for path in stage.rglob('*') if path.is_file())
    check(stage, paths)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            archive.write(path, PREFIX + '/' + path.relative_to(stage).as_posix())
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Source archive integrity check failed')
    print(f'Public source bundle: {len(paths)} files')


if __name__ == '__main__':
    main()
