# -*- coding: utf-8 -*-
"""多镜像、多连接分块下载器（仅标准库；OpenSLR 单连接只有 1~2MB/s，国内镜像更慢）。

用法:
  .venv/Scripts/python.exe -I -X utf8 scripts/pget.py --out datasets/_archives/<文件> --urls <URL1> <URL2> ...
       [--conn 8] [--chunk-mb 64]

- HTTP Range 分块并发，多个镜像轮流使用，失败自动换镜像重试；
- 断点续传按块记录到 <out>.state.json，重跑同一命令即可续传；
- 下完校验文件总长度并生成 <out>.ok 标记（内容完整性仍需 gzip -t，见 extract_datasets.sh）。
"""
import argparse
import json
import os
import queue
import shutil
import sys
import threading
import time
import urllib.request

UA = {"User-Agent": "pget/1.0 (local ASR benchmark dataset fetch)"}


def content_length(url):
    """→ (文件总字节数, 服务器是否支持 Range)。镜像站对小文件常忽略 Range 而返回 200。"""
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        if r.status == 206:
            return int(r.headers["Content-Range"].rsplit("/", 1)[1]), True
        if r.status == 200:  # 不支持分段：只能整文件一次下载（可能连 Content-Length 都没有）
            cl = r.headers.get("Content-Length")
            return (int(cl) if cl else None), False
        raise RuntimeError(f"意外的 HTTP {r.status} {url}")


def direct_download(a):
    """服务器不给 Content-Length 时的整文件下载（带重试、换镜像）"""
    for attempt in range(a.max_attempts):
        url = a.urls[attempt % len(a.urls)]
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r,                     open(a.out + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(a.out + ".part", a.out)
            for stale in (a.out + ".state.json", a.out + ".state.json.tmp"):
                if os.path.exists(stale):
                    os.remove(stale)
            shutil.rmtree(a.out + ".chunks", ignore_errors=True)
            open(a.out + ".ok", "w").close()
            print(f"[ ok  ] {a.out} ({os.path.getsize(a.out)} 字节, 整文件下载)", flush=True)
            return 0
        except Exception as e:
            print(f"[warn] {type(e).__name__}: {e}", flush=True)
            time.sleep(min(2 ** attempt, 20))
    print("[FAIL ] " + a.out, flush=True)
    return 1


def save_state(path, n_chunks, done):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"n_chunks": n_chunks, "done": sorted(done)}, f)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--urls", nargs="+", required=True)
    ap.add_argument("--conn", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=64)
    ap.add_argument("--max-attempts", type=int, default=12)
    a = ap.parse_args()

    if os.path.exists(a.out + ".ok"):
        print("[skip] 已完成:", a.out, flush=True)
        return 0
    size, range_ok = content_length(a.urls[0])
    if size is None:
        return direct_download(a)
    chunk = (a.chunk_mb << 20) if range_ok else size   # 服务器不支持 Range 时整文件作为一块
    chunks = [(i, min(i + chunk, size) - 1) for i in range(0, size, chunk)]
    n = len(chunks)
    state_path = a.out + ".state.json"
    mark_dir = a.out + ".chunks"   # 每块完成即落一个标记文件：只增不覆盖，最抗中断
    done = set()
    if os.path.isdir(mark_dir):
        done |= {int(f) for f in os.listdir(mark_dir) if f.isdigit()}
    if os.path.exists(a.out) and os.path.getsize(a.out) == size and os.path.exists(state_path):
        try:
            d = json.load(open(state_path, encoding="utf-8"))
            if d.get("n_chunks") == n:
                done |= set(d["done"])
        except Exception:
            pass
    if not done and not (os.path.exists(a.out) and os.path.getsize(a.out) == size):
        with open(a.out, "wb") as f:
            f.truncate(size)  # 预分配
    os.makedirs(mark_dir, exist_ok=True)
    print(f"[init ] {os.path.basename(a.out)}: {size / 1e9:.2f} GB, {n} 块, 已完成 {len(done)} 块, "
          f"{a.conn} 连接, {len(a.urls)} 镜像", flush=True)

    q = queue.Queue()
    for i in range(n):
        if i not in done:
            q.put(i)
    todo = sum(chunks[i][1] - chunks[i][0] + 1 for i in range(n) if i not in done)
    lock = threading.Lock()
    got = [0]
    failed = []

    def worker(wid):
        while True:
            try:
                idx = q.get_nowait()
            except queue.Empty:
                return
            start, end = chunks[idx]
            ok, last_err = False, ""
            for attempt in range(a.max_attempts):
                url = a.urls[(wid + attempt) % len(a.urls)]
                try:
                    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
                    with urllib.request.urlopen(req, timeout=60) as r, open(a.out, "r+b") as f:
                        if r.status != 206 and not (r.status == 200 and n == 1):
                            raise RuntimeError(f"HTTP {r.status}")
                        f.seek(start)
                        remaining = end - start + 1
                        while remaining:
                            buf = r.read(min(1 << 20, remaining))
                            if not buf:
                                raise RuntimeError("连接提前结束")
                            f.write(buf)
                            remaining -= len(buf)
                            with lock:
                                got[0] += len(buf)
                    ok = True
                    break
                except Exception as e:  # 换镜像重试
                    last_err = f"{type(e).__name__}: {e}"
                    time.sleep(min(2 ** attempt, 20))
            with lock:
                if ok:
                    done.add(idx)
                    open(os.path.join(mark_dir, str(idx)), "w").close()
                    save_state(state_path, n, done)
                else:
                    failed.append(idx)
                    print(f"[FAIL ] 块 {idx} 多次重试失败: {last_err}", flush=True)

    threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(a.conn)]
    for t in threads:
        t.start()
    t0 = time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(15)
        with lock:
            g = got[0]
        dt = time.time() - t0
        rate = g / dt if dt else 0.0
        eta = (todo - g) / rate if rate > 0 else float("inf")
        print(f"[{time.strftime('%H:%M:%S')}] {100 * (size - todo + g) / size:5.1f}% | {g / 1e6:.0f}MB | "
              f"{rate / 1e6:.2f} MB/s | ETA {eta / 60:.1f} min", flush=True)

    if failed or os.path.getsize(a.out) != size or len(done) != n:
        print(f"[FAIL ] 未完成: 失败块 {len(failed)} 个，请重跑同一命令续传", flush=True)
        return 1
    open(a.out + ".ok", "w").close()
    for p in (state_path, state_path + ".tmp"):
        if os.path.exists(p):
            os.remove(p)
    shutil.rmtree(mark_dir, ignore_errors=True)
    print(f"[ ok  ] {a.out} ({size / 1e9:.2f} GB) 用时 {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
