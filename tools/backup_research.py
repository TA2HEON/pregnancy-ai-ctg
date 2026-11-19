"""Offline research backup. Python standard library only; never deletes sources."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 4 * 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(BLOCK), b''):
            h.update(block)
    return h.hexdigest()


def safe_path(base, relative):
    p = (base / relative).resolve()
    if not p.is_relative_to(base.resolve()) or p == base.resolve():
        raise ValueError('Unsafe manifest path: ' + relative)
    return p


def inventory():
    names = subprocess.check_output(
        ['git', 'ls-files', '--others', '--ignored', '--exclude-standard', '-z'],
        cwd=ROOT).decode('utf-8').split('\0')
    files = []
    for name in names:
        if not name:
            continue
        p = ROOT / name
        parts = p.relative_to(ROOT).parts
        if any(x in {'__pycache__', '.pytest_cache', 'node_modules'} for x in parts):
            continue
        if p.name.startswith(('.env', '~$')) or p.name.endswith('.local.json'):
            continue
        included = name.startswith(('ctg_ml/runs/', 'ctg_ml/artifacts/', 'ctg_ml/reports/'))
        included |= (name.startswith('ctg_ml/') and p.suffix in {'.pt', '.pth', '.onnx', '.npz', '.log', '.err'})
        if included and p.is_file() and not p.is_symlink():
            s = p.stat()
            files.append({'source': str(p), 'path': 'project/' + name,
                          'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns})
    config = json.loads((ROOT / 'ctg_ml/config.json').read_text(encoding='utf-8-sig'))
    raw = Path(config['zip_path']).expanduser()
    if not raw.is_absolute():
        raw = ROOT / 'ctg_ml' / raw
    if not raw.is_file():
        raise FileNotFoundError('Original CTU ZIP is missing: ' + str(raw))
    s = raw.stat()
    files.append({'source': str(raw.resolve()), 'path': 'external/' + raw.name,
                  'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns})
    return {'format': 1, 'created_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'files': sorted(files, key=lambda x: x['path']),
            'total_bytes': sum(x['bytes'] for x in files)}


def save_json(path, data):
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def copy_verified(entry, destination):
    src = Path(entry['source'])
    before = src.stat()
    if (before.st_size, before.st_mtime_ns) != (entry['bytes'], entry['mtime_ns']):
        raise RuntimeError('Source changed since inventory: ' + str(src))
    target = safe_path(destination, entry['path'])
    target.parent.mkdir(parents=True, exist_ok=True)
    source_hash = digest(src)
    if not target.is_file() or target.stat().st_size != before.st_size or digest(target) != source_hash:
        tmp = target.with_name(target.name + '.partial')
        shutil.copyfile(src, tmp)
        if digest(tmp) != source_hash:
            raise RuntimeError('Copy verification failed: ' + str(src))
        os.replace(tmp, target)
    after = src.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError('Source changed while copying: ' + str(src))
    return {**entry, 'sha256': source_hash}


def create(destination):
    destination = destination.resolve()
    if destination.is_relative_to(ROOT) or ROOT.is_relative_to(destination):
        raise ValueError('Choose a dedicated backup folder outside the project.')
    plan = inventory()
    destination.mkdir(parents=True, exist_ok=True)
    existing = destination / 'PLAN.json'
    if existing.exists():
        old = json.loads(existing.read_text(encoding='utf-8'))
        if old['files'] != plan['files'] or old['git_head'] != plan['git_head']:
            raise ValueError('Sources changed since previous attempt. Choose a new backup folder.')
    elif any(destination.iterdir()):
        raise ValueError('Destination must be empty or a matching interrupted backup.')
    needed = sum(e['bytes'] for e in plan['files']
                 if not safe_path(destination, e['path']).is_file())
    # Leave room for a replacement of the largest file and filesystem overhead.
    reserve = max(e['bytes'] for e in plan['files']) + 1024**3
    if shutil.disk_usage(destination).free < needed + reserve:
        raise RuntimeError(f'Insufficient space: need approximately {(needed + reserve)/1024**3:.1f} GiB free.')
    save_json(existing, plan)
    completed = []
    for n, entry in enumerate(plan['files'], 1):
        completed.append(copy_verified(entry, destination))
        if n % 100 == 0 or n == len(plan['files']):
            print(f'{n}/{len(plan["files"])} files verified', flush=True)
    bundle = destination / 'source.bundle'
    temp_bundle = destination / 'source.bundle.partial'
    subprocess.run(['git', 'bundle', 'create', str(temp_bundle), 'HEAD'], cwd=ROOT, check=True)
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() != plan['git_head']:
        raise RuntimeError('Git HEAD changed during backup. Choose a new backup folder.')
    os.replace(temp_bundle, bundle)
    manifest = {**plan, 'files': completed,
                'source_bundle': {'path': 'source.bundle', 'bytes': bundle.stat().st_size, 'sha256': digest(bundle)}}
    save_json(destination / 'MANIFEST.json', manifest)
    shutil.copyfile(__file__, destination / 'backup_research.py')
    print('COMPLETE:', destination, flush=True)


def verify(destination):
    manifest = json.loads((destination / 'MANIFEST.json').read_text(encoding='utf-8'))
    entries = manifest['files'] + [manifest['source_bundle']]
    for n, entry in enumerate(entries, 1):
        p = safe_path(destination, entry['path'])
        if not p.is_file() or p.stat().st_size != entry['bytes'] or digest(p) != entry['sha256']:
            raise RuntimeError('Missing or corrupted backup file: ' + entry['path'])
        if n % 100 == 0:
            print(f'{n}/{len(entries)} files checked', flush=True)
    print(f'VERIFIED: {len(entries)} files; Git HEAD {manifest["git_head"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['inventory', 'create', 'verify'])
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    if args.command == 'inventory':
        plan = inventory()
        save_json(args.path, plan)
        print(f'{len(plan["files"])} files, {plan["total_bytes"]/1024**3:.3f} GiB -> {args.path}')
    elif args.command == 'create':
        create(args.path)
    else:
        verify(args.path.resolve())
