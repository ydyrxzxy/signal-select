"""族口径单一真源（single source of truth）。

族名、中文名、标签、高价值/未见集合、默认采样数量统一在此维护；
其他模块只从这里引用，避免多处硬编码导致漂移。
"""
from __future__ import annotations

KNOWN_CLASSES: tuple[str, ...] = (
    "entel_fm", "fm_voice", "fm_broadcast", "starlink",
    "gsm", "wifi", "tone", "noise", "qpsk_wide",
)
HV_CLASSES: tuple[str, ...] = ("entel_fm", "starlink")
UNSEEN_CLASSES: tuple[str, ...] = ("chirp", "ppm_burst", "gfsk_hop")
ALL_CLASSES: tuple[str, ...] = KNOWN_CLASSES + UNSEEN_CLASSES

# 中文类型名（高价值两族与 MenSAD 现有 type_zh 一致）
FAMILY_ZH: dict[str, str] = {
    "entel_fm": "Entel DX544 25 kHz FM",
    "starlink": "Starlink 卫星下行",
    "fm_voice": "普通 VHF 调频语音",
    "fm_broadcast": "FM 广播",
    "gsm": "GSM 数字移动通信",
    "wifi": "WiFi/窄带 OFDM",
    "tone": "单音/多音",
    "noise": "纯噪声",
    "qpsk_wide": "宽带单载波 QPSK",
    "chirp": "Chirp 未知",
    "ppm_burst": "脉冲未知",
    "gfsk_hop": "跳频未知",
}

# 合成数据标签口径：high_value / ordinary / unseen（noise 归 ordinary）
FAMILY_LABEL: dict[str, str] = {
    **{c: "high_value" for c in HV_CLASSES},
    **{c: "ordinary" for c in KNOWN_CLASSES if c not in HV_CLASSES},
    **{c: "unseen" for c in UNSEEN_CLASSES},
}

# ---------------------------------------------------------------------------
# v0.3 九族高价值口径（hv9，按《数据生成要求》/family_specs.json）
# 9 个高价值族 + 5 个普通类；与上面的 civil 口径（MenSAD 民用集 2 族高价值）并存。
# ---------------------------------------------------------------------------
HV9_HV_CLASSES: tuple[str, ...] = (
    "link16", "havequick", "link22", "link11", "link4a",
    "starlink", "spy6", "spy1d", "entel_fm",
)
HV9_ORDINARY_CLASSES: tuple[str, ...] = (
    "ordinary_fm", "ordinary_digital", "ordinary_noise", "ordinary_tone", "ordinary_ofdm",
)
HV9_ALL_CLASSES: tuple[str, ...] = HV9_HV_CLASSES + HV9_ORDINARY_CLASSES

# 中文名（与《数据生成要求》的族名一致）
HV9_FAMILY_ZH: dict[str, str] = {
    "link16": "Link 16 战术数据链",
    "havequick": "HaveQuick 跳频电台",
    "link22": "Link 22 战术数据链",
    "link11": "Link 11 战术数据链",
    "link4a": "Link 4A 战术数据链",
    "starlink": "Starlink 卫星下行",
    "spy6": "SPY-6 舰载雷达",
    "spy1d": "SPY-1D 舰载雷达",
    "entel_fm": "Entel DX544 25 kHz FM",
    "ordinary_fm": "普通 FM 广播/对讲",
    "ordinary_digital": "普通窄带数字通信",
    "ordinary_noise": "纯噪声",
    "ordinary_tone": "单音/载波",
    "ordinary_ofdm": "普通宽带 OFDM（WiFi 类）",
}

# 数据标签口径：high_value / ordinary / noise
HV9_FAMILY_LABEL: dict[str, str] = {
    **{c: "high_value" for c in HV9_HV_CLASSES},
    **{c: ("noise" if c == "ordinary_noise" else "ordinary") for c in HV9_ORDINARY_CLASSES},
}


def hv9_is_high_value(family: str | None) -> bool:
    return family in HV9_HV_CLASSES


def hv9_label_of(family: str) -> str:
    return HV9_FAMILY_LABEL[family]


DEFAULT_SNRS: tuple[float, ...] = (0.0, -5.0, -10.0, -15.0)

# 默认采样数量
BUILD_N_PER: dict[str, int] = {
    "entel_fm": 100, "fm_voice": 100, "fm_broadcast": 100, "starlink": 90,
    "gsm": 100, "wifi": 100, "tone": 80, "noise": 60, "qpsk_wide": 40,
}
REPR_N_PER: dict[str, int] = {
    "entel_fm": 45, "fm_voice": 45, "fm_broadcast": 45, "starlink": 24,
    "gsm": 45, "wifi": 45, "tone": 30, "noise": 30, "qpsk_wide": 20,
}
BUILD_N_UNSEEN = 40
REPR_N_UNSEEN = 15


def label_of(family: str) -> str:
    """返回族的数据标签（high_value/ordinary/unseen）。"""
    return FAMILY_LABEL[family]


def is_high_value(family: str | None) -> bool:
    return family in HV_CLASSES
