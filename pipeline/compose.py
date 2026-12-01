"""音轨合成：把逐段 TTS 音频按原时间轴回贴成一整条新音轨，再与视频合成。

参考实现：`bilibili/Index-Translate` 的 `video-dub/index_dub/timeline.py`（Apache-2.0），
它做的就是「配音 wav 变速回贴到原时间槽」；这里按我们的 spec 重写，并额外把
**变速幅度**记成指标（业务上就是「译制腔」的物理来源之一）。

时间轴对齐的两种情况：
  - TTS 比原槽短 → 拉慢（atempo < 1）
  - TTS 比原槽长 → 压快（atempo > 1）
  两端都受 `tempo_min/tempo_max` 限制；超出上限的段**不硬拉**（会明显失真），
  而是保留原速并记录 `overshoot` —— 这个数字就是「译文长度不匹配」的量化证据。
"""
import subprocess
from pathlib import Path

from .media import probe as media_probe


def _atempo_chain(tempo: float) -> str:
    """atempo 单次只支持 0.5~2.0，超出要串联。"""
    if abs(tempo - 1.0) < 0.02:
        return ""
    parts = []
    t = tempo
    while t < 0.5:
        parts.append(0.5); t /= 0.5
    while t > 2.0:
        parts.append(2.0); t /= 2.0
    parts.append(round(t, 4))
    return ",".join(f"atempo={p}" for p in parts)


def build_audio_track(tts_segments: list, out_path: Path,
                      total_duration: float | None = None,
                      tempo_min: float = 0.8, tempo_max: float = 1.25,
                      ffmpeg_timeout: int = 600) -> dict:
    """按原时间轴把逐段 TTS 音频拼成一条整轨。

    返回 {ok, error, segments:[{index, slot, tts_dur, tempo, overshoot}], stats}

    `ffmpeg_timeout`：ffmpeg 子进程硬超时。译制流水线必须「能失败」而不是「能挂住」——
    滤镜链一旦不收敛（见 apad 那段注释），没有超时就是整条流水线永久卡死。
    """
    usable = [s for s in tts_segments if s.get("path") and float(s.get("duration") or 0) > 0]
    if not usable:
        return {"ok": False, "error": "没有可用的 TTS 音频段", "segments": [], "stats": {}}

    fb = media_probe.ffmpeg_bin()
    if not fb:
        return {"ok": False, "error": "找不到 ffmpeg", "segments": [], "stats": {}}

    cmd = [fb, "-y", "-v", "error"]
    for s in usable:
        cmd += ["-i", s["path"]]

    filters, infos = [], []
    # 时间轴按顺序推进：**任何时刻只允许一段配音在播**。
    # 人评 S1_02 原话：「10 和 11 号序号，'That is to say' 的 'say' 和
    # 'I start from this probability' 的 'I' 同时出现，音频打架」。
    # 根因：译文太长 → 变速上限 1.25 也塞不进原槽 → 后一段的配音压到了前一段上。
    # 修法分两层：
    #   ① 上游（翻译层）按槽位时长给字符预算，让译文本来就放得下；
    #   ② 这里兜底：塞不下就把**后一段往后推**，绝不叠音。
    #      代价是配音比画面晚一点（drift 记在 stats 里），但听感上
    #      「晚半句」远好过「两个人同时说话」。
    cursor = 0.0
    for i, s in enumerate(usable):
        slot = max(float(s.get("slot_end", 0)) - float(s.get("slot_start", 0)), 0.05)
        dur = float(s.get("duration") or 0)
        tempo = dur / slot
        clamped = min(max(tempo, tempo_min), tempo_max)
        overshoot = (tempo > tempo_max) or (tempo < tempo_min)
        slot_start = float(s.get("slot_start", 0))
        start = max(slot_start, cursor)
        shift = start - slot_start
        delay_ms = int(round(start * 1000))
        chain = _atempo_chain(clamped)
        parts = []
        if chain:
            parts.append(chain)
        parts.append(f"adelay={delay_ms}|{delay_ms}")
        # 滤镜链的逗号只分隔滤镜，第一个滤镜直接接在输入标签后面
        filters.append(f"[{i}:a]" + ",".join(parts) + f"[a{i}]")
        eff_dur = dur / clamped
        cursor = start + eff_dur
        infos.append({"index": s.get("index"), "slot": round(slot, 3),
                      "tts_dur": round(dur, 3), "tempo": round(tempo, 3),
                      "applied_tempo": round(clamped, 3),
                      "overshoot": bool(overshoot),
                      "start": round(start, 3), "end": round(cursor, 3),
                      "shift": round(shift, 3)})

    mix_in = "".join(f"[a{i}]" for i in range(len(usable)))
    # `apad` 不带 whole_dur 是**无限**补静音，会让整条滤镜链永不 EOF
    # （2026-11-25 实测：ffmpeg 空转 19 分钟、CPU 1100 秒才被 kill）。
    # 这里补静音一律给 whole_dur 上限，再加 atrim 兜底，两头都封死。
    tail = ""
    if total_duration:
        tail = f"apad=whole_dur={total_duration:.3f},atrim=0:{total_duration:.3f}"
    filters.append(f"{mix_in}amix=inputs={len(usable)}:duration=longest:normalize=0,"
                   f"{tail}[aout]")

    cmd += ["-filter_complex", ";".join(filters), "-map", "[aout]",
            "-ar", "48000", "-ac", "2", str(out_path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=ffmpeg_timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"ffmpeg 合成超时（>{ffmpeg_timeout}s），已中止",
                "segments": infos, "stats": {}}
    if r.returncode != 0:
        return {"ok": False, "error": (r.stderr or "mix failed")[:400],
                "segments": infos, "stats": {}}

    stretched = [i for i in infos if abs(i["applied_tempo"] - 1.0) > 0.02]
    stats = {
        "segments": len(infos),
        "stretched": len(stretched),
        "overshoot": sum(1 for i in infos if i["overshoot"]),
        # overshoot 分两向，因为**后果完全不同**：
        #   配音比槽位长（tempo > 上限）→ 变速拉不动 → 后面全被推后（漂移），
        #     这是人评「音频打架」的根因；
        #   配音比槽位短（tempo < 下限）→ 留一段静音（画面声音对不齐），
        #     不会叠音，严重程度低一个量级。
        "overshoot_long": sum(1 for i in infos if i["tempo"] > tempo_max),
        "overshoot_short": sum(1 for i in infos if i["tempo"] < tempo_min),
        # required_* = 想要达到的变速比（可能超出 [tempo_min, tempo_max]）；
        # applied_*  = 实际施加的变速比（已被夹在区间内，永远合法）。
        # 两个都报：required 是「译文长度不匹配」的证据，applied 是「实际做了什么」。
        # （v1 只报 max_tempo，读起来像违反了 25% 上限，其实那是 required 值。）
        "max_required_tempo": max((i["tempo"] for i in infos), default=1.0),
        "min_required_tempo": min((i["tempo"] for i in infos), default=1.0),
        "max_applied_tempo": max((i["applied_tempo"] for i in infos), default=1.0),
        "min_applied_tempo": min((i["applied_tempo"] for i in infos), default=1.0),
        "tempo_bounds": [tempo_min, tempo_max],
        "mean_abs_stretch": round(
            sum(abs(i["applied_tempo"] - 1.0) for i in infos) / max(len(infos), 1), 4),
        # 时间轴漂移：塞不进原槽的段把后面全往后推，最后累计落后多少秒。
        # 这是「不叠音」的代价，必须报出来 —— 漂移一大就说明译文还是太长。
        "max_shift": round(max((i["shift"] for i in infos), default=0.0), 3),
        "total_shift": round(sum(i["shift"] for i in infos), 3),
        "shifted_segments": sum(1 for i in infos if i["shift"] > 0.01),
    }
    return {"ok": True, "error": "", "segments": infos, "stats": stats}


def mux(video: Path, audio: Path, out_path: Path, shortest: bool = True,
        ffmpeg_timeout: int = 600) -> tuple[bool, str]:
    """视频流 copy（不重编码）+ 新音轨 → 成片。

    视频不重编码是刻意的：译制流水线里画面通常不需要改，copy 能省掉一次有损重编码。
    """
    fb = media_probe.ffmpeg_bin()
    if not fb:
        return False, "找不到 ffmpeg"
    cmd = [fb, "-y", "-v", "error", "-i", str(video), "-i", str(audio),
           "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
           "-b:a", "160k", "-movflags", "+faststart"]
    if shortest:
        cmd.append("-shortest")
    cmd.append(str(out_path))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=ffmpeg_timeout)
    except subprocess.TimeoutExpired:
        return False, f"ffmpeg 封装超时（>{ffmpeg_timeout}s），已中止"
    if r.returncode != 0:
        return False, (r.stderr or "mux failed")[:400]
    return True, ""
