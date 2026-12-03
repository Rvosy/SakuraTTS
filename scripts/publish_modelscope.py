"""发布四份整合包，切换桌宠下载入口后清理旧发行文件。"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path, PurePosixPath

REPO = 'SuzushimaArisu/SakuraTTS'
BASE_URL = f'https://modelscope.cn/models/{REPO}/resolve/master/'
PLATFORMS = {'windows-x64': ('win', '7z'), 'macos-arm64': ('mac-arm64', 'tar.gz')}


def release_number(paths, date):
    used = {path.split('/')[1] for path in paths if path.startswith('previews/')}
    number = date
    suffix = 1
    while number in used:
        suffix += 1
        number = f'{date}-{suffix}'
    return number


def packages(directory, release, commit):
    records = []
    for platform, (label, extension) in PLATFORMS.items():
        for chinese in (False, True):
            languages = ['zh', 'ja', 'en'] if chinese else ['ja', 'en']
            target = platform + ('-zh' if chinese else '')
            folder = directory / f'release-{target}'
            archive = folder / f'SakuraTTS-{target}.{extension}'
            report = json.loads((folder / 'compression-report.json').read_text(encoding='utf-8'))
            name = f'SakuraTTS-{label}-{"-".join(languages)}-{release}.{extension}'
            path = f'previews/{release}/{name}'
            records.append((archive, {
                'platform': platform, 'languages': languages, 'path': path, 'url': BASE_URL + path,
                'bytes': archive.stat().st_size, 'unpackedBytes': report['unpacked_bytes'],
                'sourceCommit': commit, 'releaseId': release,
                'validation': 'cpu-synthesis-and-idle' if platform == 'windows-x64' else 'imports-and-managed-http',
            }))
    return records


def download_page(release, records):
    rows = []
    for row in records:
        platform = 'Windows x64' if row['platform'] == 'windows-x64' else 'Mac · Apple silicon'
        languages = '中日英' if 'zh' in row['languages'] else '日英'
        name = PurePosixPath(row['path']).name
        rows.append(f"| {platform} | {languages} | [{name}]({row['url']}) | {row['bytes'] / 1e9:.2f} GB |")
    return '\n'.join([
        '---', 'license: other', '---', '# SakuraTTS', '',
        f'当前版本 **{release}**。支持 GPT-SoVITS V2、V2Pro、V2ProPlus 和 V5 Turbo / Dev。', '',
        '| 平台 | 语言 | 下载 | 大小 |', '| --- | --- | --- | ---: |', *rows, '',
        'Sakura 桌宠用户在插件设置中点击“下载并安装”即可更新日英包。需要普通话时，下载中日英包并选择“导入整合包”。'
        '更新后沿用原角色权重和参考录音，首次合成会准备模型和参考缓存。', '',
        '独立使用请解压并按包内 README 配置角色。Windows 支持 CPU、CUDA、DirectML，Apple silicon 使用 MLX。'
        '完整包自带运行环境和共用 V5 Vocoder。V5 LoRA 还需准备对应底模。', '',
        '项目代码采用 MIT 许可，随包资源的来源和许可见 `licenses/`。', '',
    ])


def publish(api, directory, commit):
    existing = {row.path for row in api.list_repo_files(REPO, 'model')}
    date = datetime.now(timezone(timedelta(hours=8))).strftime('%y%m%d')
    release = release_number(existing, date)
    artifacts = packages(directory, release, commit)
    records = [row for _, row in artifacts]
    for archive, row in artifacts:
        api.upload_file(REPO, 'model', archive, row['path'], commit_message=f'上传 {archive.name}')
    sizes = {row.path: row.size for row in api.list_repo_files(REPO, 'model')}
    for row in records:
        if sizes.get(row['path']) != row['bytes']:
            raise ValueError('魔搭文件缺失或尺寸不匹配：' + row['path'])
    index = {'channel': 'preview', 'releaseId': release, 'sourceCommit': commit,
             'packages': [row for row in records if 'zh' not in row['languages']],
             'variants': [row for row in records if 'zh' in row['languages']]}
    for name, content in [('README.md', download_page(release, records)),
                          ('latest-preview.json', json.dumps(index, ensure_ascii=False, indent=2))]:
        api.upload_file(REPO, 'model', content.encode(), name, commit_message=f'更新 {release} 下载入口')
    old = sorted(path for path in existing if PurePosixPath(path).match('previews/*/SakuraTTS-*')
                 and path.endswith(('.7z', '.tar.gz', '.sha256')))
    if old:
        result = api.delete_files(REPO, 'model', old, commit_message=f'清理 {release} 以前的整合包')
        if result['failed_files']:
            raise RuntimeError(result['failed_files'])
    print(json.dumps(index, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    from modelscope_hub import HubApi
    publish(HubApi(token=os.environ['MODELSCOPE_TOKEN']), args.directory, args.commit)
