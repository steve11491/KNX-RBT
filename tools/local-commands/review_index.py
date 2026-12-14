"""A separate index exposes all clean candidates, including content-review failures."""
from common import *


def main():
    records=[r for family in ('originals','design','clone') for r in read_records(OUT/f'{family}-verified.jsonl')]
    data=[dict(id=r['id'],text=r['text'],action=CLASSES[r['class_id']][1],age=r['age_style'],
        gender=r['gender_style'],delivery=r['delivery'],family=r['family'],split=r['split'],
        transcript=r['asr_transcript'],status=r['content_check'],wav=r['wav']) for r in records]
    (OUT/'原音试听数据.js').write_text('window.samples='+json.dumps(data,ensure_ascii=False)+';',encoding='utf-8')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>合成原音核听</title>
<style>body{font:15px system-ui;margin:28px;color:#233647;background:#f6f8fa}select{padding:8px;margin:6px}table{width:100%;border-collapse:collapse;background:white}th,td{padding:10px;text-align:left;border-bottom:1px solid #ddd}.flag{background:#fff3dd}audio{width:240px}</style>
<h1>真人录音与合成原音 · 内容核对</h1><p>黄色条目表示自动转写有歧义：合成项未加入训练，真人原录音保留用户文件名标签。年龄和性别为目标听感；均尚未人工核听。</p>
<div id="filters"></div><p id="count"></p><table><thead><tr><th>编号 / 来源</th><th>目标功能 / 文字</th><th>音色 / 发声</th><th>自动转写 / 状态</th><th>试听</th></tr></thead><tbody></tbody></table>
<script src="原音试听数据.js"></script><script>
const fields={action:'功能',age:'年龄听感',gender:'性别听感',family:'来源',status:'内容核对'};Object.keys(fields).forEach(k=>{let s=document.createElement('select');s.id=k;s.add(new Option(fields[k],''));[...new Set(samples.map(r=>r[k]))].sort().forEach(v=>s.add(new Option(v,v)));s.onchange=render;document.querySelector('#filters').append(s)});
function render(){let rows=samples.filter(r=>Object.keys(fields).every(k=>!document.getElementById(k).value||document.getElementById(k).value===r[k]));document.querySelector('#count').textContent=`共 ${rows.length} 条`;let b=document.querySelector('tbody');b.innerHTML='';rows.forEach(r=>{let tr=document.createElement('tr');if(r.status!=='asr_pass')tr.className='flag';[`${r.id} / ${r.family}`,`${r.action} / ${r.text}`,`${r.age} ${r.gender} / ${r.delivery}`,`${r.transcript} / ${r.status==='asr_pass'?'自动核对通过':'需核听'}`].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});let td=document.createElement('td'),a=document.createElement('audio');a.controls=true;a.preload='none';a.src=r.wav;td.append(a);tr.append(td);b.append(tr)})}render();</script></html>'''
    (OUT/'原音核听.html').write_text(page,encoding='utf-8')
    print(f'Clean review index: {len(data)} files',flush=True)


if __name__=='__main__':
    main()
