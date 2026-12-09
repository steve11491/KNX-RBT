"""Loopback-only explicit human review; ASR scores never approve a sample."""
import html
import os
import sys
from pathlib import Path

from workflow import ROOT, RUNTIME, candidates, current_decision, decide, export_reviewed, state, statistics

os.environ["TEMP"] = str(RUNTIME)
os.environ["TMP"] = str(RUNTIME)
os.environ["GRADIO_TEMP_DIR"] = str(RUNTIME / "gradio")
os.environ["HF_HUB_OFFLINE"] = "1"
import gradio as gr


def choices():
    saved = state()
    items = sorted(candidates(), key=lambda r: (current_decision(r, saved).get("status", "pending") != "pending", r["kind"] != "positive", not r["priority"], r["id"]))
    badges = {"approved": "通过", "rejected": "剔除", "pending": "待核听"}
    options = [(f"[{badges[current_decision(r, saved).get('status', 'pending')]}] {'正' if r['kind']=='positive' else '负'} | {r['text']} | {r['id']}", r["id"]) for r in items]
    return items, options


def progress():
    stats = statistics()
    message = "\n\n".join(f"**{'正样本' if k=='positive' else '负样本'}**：通过 {v['approved']} · 剔除 {v['rejected']} · 待核听 {v['pending']}" for k, v in stats.items())
    saved = state()
    bulk = sum(current_decision(r,saved).get("approval_method") == "user_chat_bulk" for r in candidates())
    return message + (f"\n\n已按聊天指示批量确认 **{bulk} 条**，无需逐条点击。记录保留批量确认来源，不标记为逐条试听。" if bulk else "")


def show(item_id):
    item = next((r for r in candidates() if r["id"] == item_id), None)
    if not item:
        return None, "请选择音频。", False, ""
    d = current_decision(item, state())
    rule = "完整、清楚地读出目标四个字，恰好重复两次，没有多字、漏字或明显失真。" if item["kind"] == "positive" else "与显示的拟定文本相符，且确实不包含任一完整目标词；近音词与单次呼叫按当前规则判为负样本。"
    info = f"### {'正样本' if item['kind']=='positive' else '负样本'}：{html.escape(item['text'])}\n\n{rule}\n\n来源：{item['source_model']}；{'优先核听' if item['priority'] else '待人工确认'}\n\n自动转写：{html.escape(item['asr'])}\n\n备注：{html.escape(item['note'])}\n\n**自动转写只供参考，不替代听音。**"
    return item["path"], info, False, d.get("note", "")


def refresh():
    items, options = choices()
    first = items[0]["id"] if items else None
    return gr.update(choices=options, value=first), progress(), *show(first)


def save(item_id, confirmed, note, status):
    try:
        decide(item_id, status, confirmed, note)
    except Exception as error:
        raise gr.Error(str(error))
    return refresh()


def export():
    result = export_reviewed()
    training = f"已有 {result['development_experiments']} 个开发训练记录。" if result['training_started'] else "尚无开发训练记录。"
    return "已导出已通过样本的分阶段清单；尚未通过的样本已排除。" + training + "\n\n" + str(result["review"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with gr.Blocks(title="KWS 人工核听与筛选") as demo:
        gr.Markdown("# KWS 人工核听与筛选\n先审基础音频；剔除一条正样本后，其全部增强版本会在导出时排除。当前规则仅将完整的‘小诺小诺’或‘康伴康伴’视为唤醒词。")
        stats = gr.Markdown()
        selector = gr.Dropdown(label="待审音频（优先展示未核听和有歧义的样本）", choices=[])
        audio = gr.Audio(type="filepath", label="试听原音频", interactive=False)
        description = gr.Markdown()
        confirmed = gr.Checkbox(label="我已实际试听，并按上述规则人工确认", value=False)
        note = gr.Textbox(label="备注 / 剔除原因", placeholder="例如：漏读一次、发音错误、出现额外词、听不清")
        with gr.Row():
            approve = gr.Button("通过并转到下一条", variant="primary")
            reject = gr.Button("剔除并转到下一条")
            reset = gr.Button("改回待核听")
            reload_button = gr.Button("刷新清单（加入新生成的负样本）")
        outputs = [selector, stats, audio, description, confirmed, note]
        selector.change(show, [selector], [audio, description, confirmed, note])
        approve.click(lambda a,b,c: save(a,b,c,"approved"), [selector,confirmed,note], outputs)
        reject.click(lambda a,b,c: save(a,b,c,"rejected"), [selector,confirmed,note], outputs)
        reset.click(lambda a,b,c: save(a,False,c,"pending"), [selector,confirmed,note], outputs)
        reload_button.click(refresh, None, outputs)
        export_button = gr.Button("导出已通过样本的分阶段清单")
        export_result = gr.Markdown()
        export_button.click(export, None, export_result)
        gr.Markdown("已记录的聊天批量确认无需逐条重复点击；这里可随时修正个别标签。开发训练记录与报告见工程 tools/kws-training；真人实测和误唤醒验收上限仍待补齐。")
        demo.load(refresh, None, outputs)
    demo.queue().launch(server_name="127.0.0.1", server_port=7864, inbrowser=False,
                        allowed_paths=[str(ROOT / "raw音频")], show_error=True)
