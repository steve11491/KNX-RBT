# -*- coding: utf-8 -*-
"""健康播报文本归一化（原型）：把数字/单位/日期/时间转成 TTS 前端能读对的中文。

用法（自测）: .venv/Scripts/python.exe -I -X utf8 scripts/tts_norm.py --selftest

背景（2026-12-01 实测）: Kokoro 的 espeak 前端把 "132/78" 读成"一百三二 + 英文 slash + 七八十"、
"5.6mmol/L" 读成"五六 + 英文 em-mol-slash-el"、"5.6" 的小数点被丢弃。
所以健康数据必须先归一化再送 TTS。读法规则属于产品决策，这里的映射是建议默认值，需产品确认。
"""
import re
import sys

D = "零一二三四五六七八九"
# (单位正则, 中文读法)；None 表示只读数、不读单位（如 "血糖5.6" 比 "5.6毫摩尔每升" 更口语）
UNITS = [
    (r"mmol/L", None), (r"mmHg", None),
    (r"kg", "公斤"), (r"cm", "厘米"), (r"mm", "毫米"), (r"mg", "毫克"), (r"g", "克"),
    (r"mL|ml", "毫升"), (r"L", "升"), (r"kcal", "千卡"),
    (r"℃|°C", "度"), (r"bpm|次/分钟|次/分", "次每分钟"), (r"%", "百分之"),
]
_NUM = r"\d+(?:\.\d+)?"
_UNIT_RE = re.compile(rf"({_NUM})\s*({'|'.join(p for p, _ in UNITS)})")
_PREFIX = re.compile(r"(凌晨|早上|上午|中午|下午|晚上)\s*$")


def int_cn(n: int) -> str:
    """整数 → 中文（10 ≤ n < 10000 按口语读法；其余逐位）"""
    if n < 10:
        return D[n]
    if n < 20:
        return "十" + (D[n % 10] if n % 10 else "")
    if n < 100:
        return D[n // 10] + "十" + (D[n % 10] if n % 10 else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return D[h] + "百" + ("" if r == 0 else "零" + D[r] if r < 10 else "一十" + (D[r % 10] if r % 10 else "") if r < 20 else int_cn(r))
    if n < 10000:
        th, r = divmod(n, 1000)
        return D[th] + "千" + ("" if r == 0 else "零" + int_cn(r) if r < 100 else int_cn(r))
    return "".join(D[int(c)] for c in str(n))


def _num_cn(s: str, digits=False) -> str:
    if digits or (len(s) > 1 and s[0] == "0"):  # 年份 / "09" 这类逐位读
        return "".join(D[int(c)] for c in s)
    return int_cn(int(s))


def _dec_cn(s: str, digits=False) -> str:
    a, _, b = s.partition(".")
    out = _num_cn(a, digits) if a else ""
    if b:
        out += "点" + "".join(D[int(c)] for c in b)   # 小数部分逐位读
    return out


def _time(m):
    h, mi = int(m.group(1)), int(m.group(2))
    pm = _PREFIX.search(m.string[:m.start()])
    if pm:  # 已有时段前缀 → 按 12 小时制
        if h > 12 and pm.group(1) in ("下午", "晚上", "凌晨"):
            h -= 12
        hh = int_cn(h)
    elif h > 12:
        hh = ("下午" if h < 18 else "晚上") + int_cn(h - 12)
    elif h < 6:
        hh = "凌晨" + int_cn(h)
    else:
        hh = int_cn(h)
    return hh + "点" + ("半" if mi == 30 else "整" if mi == 0 else int_cn(mi) + "分")


def normalize_health(text: str) -> str:
    t = text
    t = re.sub(r"(\d{1,2}):(\d{2})", _time, t)                              # 9:30 → 九点半
    t = re.sub(r"(\d{4})年", lambda m: _num_cn(m.group(1), digits=True) + "年", t)  # 2026年 → 二零二六年
    t = re.sub(r"(\d{2,3})\s*/\s*(\d{2,3})", lambda m: f"高压{_num_cn(m.group(1))}，低压{_num_cn(m.group(2))}", t)
    t = re.sub(rf"({_NUM})\s*[~～\-—到]\s*({_NUM})", lambda m: f"{_dec_cn(m.group(1))}到{_dec_cn(m.group(2))}", t)

    def _unit(m):
        num, unit = m.group(1), m.group(2)
        cn = next(cn for pat, cn in UNITS if re.fullmatch(pat, unit))
        return "百分之" + _dec_cn(num) if cn == "百分之" else _dec_cn(num) + (cn or "")

    t = _UNIT_RE.sub(_unit, t)
    # 量词前的 2 读"两"：2小时/2个/2次/2天…（12、20 等不受影响）
    t = re.sub(r"(?<![\d.])2(?=小时|个|次|天|位|片|粒|块|周|月|年|种|样|项|杯|碗|袋|盒|瓶|口|步|遍|顿|份|组|套|双|对|斤)", "两", t)
    return re.sub(_NUM, lambda m: _dec_cn(m.group(0)), t)                    # 其余数字


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--selftest" in sys.argv:
        cases = [
            ("今天血压132/78，数值正常。", "今天血压高压一百三十二，低压七十八，数值正常。"),
            ("空腹血糖是5.6mmol/L。", "空腹血糖是五点六。"),
            ("体重65.2kg，减少了0.5kg。", "体重六十五点二公斤，减少了零点五公斤。"),
            ("血氧饱和度是98%，心率每分钟72次。", "血氧饱和度是百分之九十八，心率每分钟七十二次。"),
            ("二甲双胍0.5g，每天两次。", "二甲双胍零点五克，每天两次。"),
            ("阿司匹林肠溶片100mg。", "阿司匹林肠溶片一百毫克。"),
            ("2026年12月3日上午9:30复诊。", "二零二六年十二月三日上午九点半复诊。"),
            ("晚上10:00提醒您。", "晚上十点整提醒您。"),
            ("今天是11月30日，气温8到15度。", "今天是十一月三十日，气温八到十五度。"),
            ("腰围88cm，臀围96cm，腰臀比0.92。", "腰围八十八厘米，臀围九十六厘米，腰臀比零点九二。"),
            ("步数是5236步，目标是6000步。", "步数是五千二百三十六步，目标是六千步。"),
            ("餐后2小时血糖8.9mmol/L，每天2次，每次1片。", "餐后两小时血糖八点九，每天两次，每次一片。"),
            ("连续12天，共2周。", "连续十二天，共两周。"),
        ]
        bad = 0
        for src, want in cases:
            got = normalize_health(src)
            flag = "ok  " if got == want else "FAIL"
            bad += got != want
            print(f"[{flag}] {src}\n       → {got}" + ("" if got == want else f"\n       期望: {want}"))
        print("自测:", "全部通过" if not bad else f"{bad} 条不符")
        sys.exit(1 if bad else 0)
    for a in sys.argv[1:]:
        print(normalize_health(a))
