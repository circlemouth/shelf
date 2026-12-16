"""Git の作業ツリーと git archive の両方でビルド元を記録する。"""
import re
import subprocess


def source_revision(root):
    # 展開先の親が別の Git リポジトリでも、その HEAD を採用しない。
    if (root / '.git').exists():
        try:
            value = subprocess.check_output(
                ['git', '-C', str(root), 'rev-parse', '--verify', 'HEAD'],
                text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    else:
        try:
            value = (root / '.shelf-revision').read_text(encoding='ascii').strip()
        except (OSError, UnicodeError):
            return None
    return value if re.fullmatch(r'[0-9a-f]{40}(?:[0-9a-f]{24})?', value) else None
