"""字幕生成与烧录（ASS）。

为什么用 ASS 而不是 SRT：
  - ASS 能精确控制字号/描边/位置，**烧录后不会遮住画面主体**（译制片的硬要求）；
  - ASS 自带时间轴微调（\\t），后面做「对齐口型」时可以在字幕层面补偿。

烧录走 ffmpeg 的 libass（gyan 完整版带）。如果烧录失败，spec 里的降级路径是
「只输出外挂字幕（.ass/.srt），不烧录」—— 成片仍然可用，只是不能直接发。
"""
import subprocess
from pathlib import Path

from .media import probe as media_probe


def _fmt(t: float) -> str:
    """ASS 时间格式 h:mm:ss.cc"""
    if t < 0:
        t = 0
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


# 单行字幕的字符上限（人评 S2_03 原话：「单行中文字幕宜控制在 10 至 14 字，
# 部分来源建议更严的 12 字以内」）。
# 竖屏更保守：屏宽只有横屏的一半，行长了会顶到画面两侧。
MAX_CHARS_LANDSCAPE = 14
MAX_CHARS_PORTRAIT = 12

# 拉丁文字的上限另算：中文 14 字 ≈ 英文 28 词/字符？不 —— 中文字符宽度约是
# 拉丁字符的两倍，所以同样的像素宽度下，英文能放**更多**字符。
# 广播字幕的通行口径是「一行 ≤ 42 个拉丁字符、最多两行」。
MAX_CHARS_LATIN_LANDSCAPE = 42
MAX_CHARS_LATIN_PORTRAIT = 28

# 中文断句优先切在这些标点后面（切在标点前，标点留在上一行末尾）
_CJK_BREAKS = "，。！？；：、…—"


def wrap_text(text: str, max_chars: int, cjk: bool = True) -> str:
    """把一条字幕断成不超过 max_chars 字的一行（多行用 \\N 分隔）。

    为什么要自己断、而不是交给 libass 的 WrapStyle=0：
      libass 的自动换行只保证不超出画面宽度，**不保证断在语义停顿处**，
      会把「他宣布，美国和中国…」断成「他宣布，美国和」这种半句话
      （人评 S2_03：「断句有问题」）。
    """
    text = (text or "").strip()
    if not text or len(text) <= max_chars:
        return text

    if not cjk:
        # 英文按空格断词，尽量填满一行
        words, lines, cur = text.split(), [], ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if len(cand) > max_chars and cur:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            lines.append(cur)
        return "\\N".join(lines)

    # 中文：先按标点切成分句，再把过长的分句硬切
    clauses, buf = [], ""
    for ch in text:
        buf += ch
        if ch in _CJK_BREAKS:
            clauses.append(buf)
            buf = ""
    if buf:
        clauses.append(buf)

    lines, cur = [], ""
    for cl in clauses:
        if len(cl) > max_chars:
            if cur:
                lines.append(cur)
                cur = ""
            while len(cl) > max_chars:
                # 标点不落行首：切点后紧跟标点时，把它留在本行末尾
                # （硬切会把「，」留在下一行开头 —— 人评说的「断句有问题」）。
                # 代价是这一行可能比上限多 1 个字（标点本身不占视觉宽度）。
                if cl[max_chars] in _CJK_BREAKS:
                    lines.append(cl[:max_chars + 1])
                    cl = cl[max_chars + 1:]
                else:
                    lines.append(cl[:max_chars])
                    cl = cl[max_chars:]
            cur = cl
            continue
        cand = cur + cl
        if len(cand) > max_chars and cur:
            lines.append(cur)
            cur = cl
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return "\\N".join(lines)


def build_ass(segments: list, out_path: Path, width: int = 1280, height: int = 720,
              font: str = "Microsoft YaHei", font_size: int = 42,
              margin_v: int = 32, max_chars: int | None = None) -> Path:
    """segments: 带 start/end/text 的字幕段（时间轴沿用源片）。

    margin_v: 字幕底边距（ASS MarginV）。默认 32 是「贴着画面底」的通用值，
    但**擦除过字幕的片子应该把新字幕放回原来那条带里** —— 否则新字幕比
    被擦掉的原字幕更靠下，观众一眼看出「换过字幕」（人评原话：
    「中文字幕太靠下」「没有擦除掉原本的字幕」）。
    调用方按被擦字幕带算：
        margin_v = height - (带中心 + font_size * 0.6)

    max_chars: 单行字数上限。默认按**画幅 + 文字类型**自动取
    （中文横屏 14 / 竖屏 12；拉丁横屏 42 / 竖屏 28），
    超过就按标点断行 —— 断句是人评明确提出的要求，不能交给渲染器随手切。
    """
    portrait = height > width
    cjk_limit = max_chars if max_chars is not None else (
        MAX_CHARS_PORTRAIT if portrait else MAX_CHARS_LANDSCAPE)
    latin_limit = max_chars if max_chars is not None else (
        MAX_CHARS_LATIN_PORTRAIT if portrait else MAX_CHARS_LATIN_LANDSCAPE)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    head = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        # 主色白、副色黄(卡拉OK用不到)、描边黑、粗体、Alignment=2 底部居中
        f"Style: Main,{font},{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,2.4,1.2,2,40,40,%d,1" % int(margin_v),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    lines = list(head)
    for i, s in enumerate(segments, 1):
        raw = (getattr(s, "text", "") or "").replace("\n", "\\N")
        cjk = _is_cjk(raw)
        text = wrap_text(raw, cjk_limit if cjk else latin_limit, cjk=cjk)
        lines.append(
            f"Dialogue: 0,{_fmt(s.start)},{_fmt(s.end)},Main,,0,0,0,,{text}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _is_cjk(text: str) -> bool:
    """文本是不是以中文为主（决定断行规则：中文按标点断，英文按词断）。"""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk * 2 >= max(len(text), 1)


def build_srt(segments: list, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def ts(t: float) -> str:
        h = int(t // 3600); m = int((t % 3600) // 60); s = t % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")

    rows = []
    for i, s in enumerate(segments, 1):
        rows.append(f"{i}\n{ts(s.start)} --> {ts(s.end)}\n{s.text}\n")
    out_path.write_text("\n".join(rows), encoding="utf-8")
    return out_path


def burn_in(video: Path, ass_path: Path, out_path: Path,
            audio: Path | None = None) -> tuple[bool, str]:
    """把 ASS 烧录进画面。audio 为 None 时保留原音轨。

    返回 (成功?, 错误信息)。失败不抛异常 —— 由上层按 spec 降级。
    """
    fb = media_probe.ffmpeg_bin()
    if not fb:
        return False, "找不到 ffmpeg"
    # 字幕路径交给 ffmpeg 的 filter 参数时，`:` `\` `'` 都要转义，
    # 而且路径里带中文/空格时 ffmpeg 的 filter 解析器仍会挑眉。
    # 最稳的做法：**切到字幕所在目录，用纯文件名引用**，其余路径给绝对路径。
    ass_path = Path(ass_path)
    cwd = ass_path.resolve().parent
    cmd = [fb, "-y", "-v", "error", "-i", str(Path(video).resolve())]
    if audio:
        cmd += ["-i", str(Path(audio).resolve())]
    vf = "ass=filename=" + ass_path.name.replace(":", "\\:").replace("'", "\\'")
    cmd += ["-vf", vf]
    if audio:
        cmd += ["-map", "0:v", "-map", "1:a"]
    else:
        cmd += ["-map", "0:v", "-map", "0:a?"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k", str(Path(out_path).resolve())]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=str(cwd))
    if r.returncode != 0:
        return False, (r.stderr or "burn-in failed")[:400]
    return True, ""
