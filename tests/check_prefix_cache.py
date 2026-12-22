"""对拍跨请求前缀 KV/GDN 复用：默认构建与 WUKONG_NO_PREFIX_CACHE=1 的服务逐请求比较。

每个请求分别发给开启前缀复用的服务和关闭前缀复用的服务，比较正文、finish_reason
与 usage；请求序列覆盖冷启动、相同请求重复、strict extension（同前缀更长）、
分叉、短提示、多轮历史追加、图片请求（rows 路径必须清空前缀）、停止序列、
max tokens 截断、流式与非流式。用固定 seed 的 temperature 采样也要求一致。
"""
import argparse
import base64
import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bin', default=None, help='wukong 可执行文件，默认仓库 zig-out/bin/wukong')
parser.add_argument('--model', default='/mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf')
parser.add_argument('--mmproj', default=None, help='可选：视觉投影器，用于图片请求对拍')
parser.add_argument('--host', default='127.0.0.1')
parser.add_argument('--base-port', type=int, default=18510)
parser.add_argument('--threads', type=int, default=8)
parser.add_argument('--backend', default='cpu', choices=('cpu', 'cuda'))
parser.add_argument('--no-spec', action='store_true', help='服务带 --no-spec 启动（关闭推测解码，tap 不启用）')
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]
binary = Path(args.bin) if args.bin else root / 'zig-out/bin/wukong'
if not binary.exists():
    sys.exit(f'missing binary: {binary}; run make cpu first')

if args.mmproj is None:
    default_mmproj = Path(args.model).parent / 'mmproj-F16.gguf'
    if default_mmproj.exists():
        args.mmproj = str(default_mmproj)


def wait_server(port, proc):
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'server on port {port} exited: {proc.returncode}')
        try:
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            conn.request('GET', '/v1/absent')
            conn.getresponse().read()
            conn.close()
            return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f'server on port {port} did not start')


def start(port, extra_env, extra_args=()):
    env = dict(os.environ)
    env.update(extra_env)
    cmd = [str(binary), 'serve', args.model, '--model', 'qwen', '--host', args.host,
           '--port', str(port), '--backend', args.backend, '--threads', str(args.threads), *extra_args]
    log = tempfile.NamedTemporaryFile(prefix='wukong-prefix-', suffix='.log', delete=False)
    log.close()
    with open(log.name, 'ab') as out:
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
    try:
        wait_server(port, proc)
    except Exception:
        proc.terminate()
        raise RuntimeError(f'server failed to start, log: {log.name}')
    return proc, log.name


def post(port, path, payload, status=200):
    conn = http.client.HTTPConnection(args.host, port, timeout=600)
    body = json.dumps(payload)
    headers = {'Content-Type': 'application/json'}
    if path == '/v1/messages':
        headers['anthropic-version'] = '2023-06-01'
    conn.request('POST', path, body, headers)
    resp = conn.getresponse()
    raw = resp.read()
    ctype = resp.headers.get('Content-Type', '')
    conn.close()
    assert resp.status == status, (path, resp.status, raw[:500])
    if ctype == 'text/event-stream':
        lines = [line[6:].strip() for line in raw.splitlines() if line.startswith(b'data: ')]
        if path == '/v1/messages':
            # Anthropic 事件没有 [DONE]。
            events = [json.loads(x) for x in lines if x != b'[DONE]']
            return {'_stream': True, 'events': events}
        assert lines[-1] == b'[DONE]'
        events = [json.loads(x) for x in lines[:-1]]
        return {'_stream': True, 'events': events}
    return json.loads(raw)


def chat_payload(content, **kw):
    p = {'model': 'qwen', 'temperature': 0, 'messages': [{'role': 'user', 'content': content}],
         'max_completion_tokens': 32}
    p.update(kw)
    return p


def normalize(result):
    """去掉每次请求都会变化的 id 与时间戳。"""
    if isinstance(result, dict):
        out = {}
        for key, value in result.items():
            if key in ('id', 'created', 'created_at', 'sequence_number'):
                continue
            out[key] = normalize(value)
        return out
    if isinstance(result, list):
        return [normalize(v) for v in result]
    return result


def compare_result(a, b, label):
    na, nb = normalize(a), normalize(b)
    assert na == nb, (label, na, nb)
    return a


def compare_chat(on, off, payload, label):
    return compare_result(post(on, '/v1/chat/completions', payload),
                          post(off, '/v1/chat/completions', payload), label)


def compare_path(on, off, path, payload, label):
    return compare_result(post(on, path, payload), post(off, path, payload), label)


def chat_text(result):
    if result.get('_stream'):
        return ''.join(e['choices'][0]['delta'].get('content', '') for e in result['events']
                       if e['choices'])
    return result['choices'][0]['message']['content']


def main():
    on_port, off_port = args.base_port, args.base_port + 1
    extra = ('--no-spec',) if args.no_spec else ()
    proc_on, log_on = start(on_port, {'WUKONG_PREFIX_STAT': '1'}, extra)
    proc_off, log_off = start(off_port, {'WUKONG_NO_PREFIX_CACHE': '1'}, extra)
    try:
        # 1. 冷启动与重复请求。
        p_long = ('请用一百字左右介绍杭州的历史地理文化。' * 8)
        cold = compare_chat(on_port, off_port, chat_payload(p_long), 'cold')
        assert len(chat_text(cold)) > 0
        repeat = compare_chat(on_port, off_port, chat_payload(p_long), 'repeat')
        assert chat_text(repeat) == chat_text(cold)
        assert repeat['usage'] == cold['usage']

        # 2. strict extension：同一前缀后追加文本，触发复用。
        ext = compare_chat(on_port, off_port,
                           chat_payload(p_long + '另外请用一句话回答：1+1 等于几？'), 'extension')
        assert len(chat_text(ext)) > 0
        # 复用后保存新终态，再扩展一次。
        ext2 = compare_chat(on_port, off_port,
                            chat_payload(p_long + '另外请用一句话回答：1+1 等于几？再补充一点。'), 'extension2')

        # 3. 分叉（同长度前缀但后续不同）和短提示（miss）。
        other = compare_chat(on_port, off_port, chat_payload('杭州有什么著名景点？请简短回答。'), 'diverge')
        shorter = compare_chat(on_port, off_port, chat_payload('杭州'), 'shorter')
        assert len(chat_text(other)) > 0 and len(chat_text(shorter)) > 0
        # 分叉之后再回到长提示，应重新建立缓存且输出一致。
        compare_chat(on_port, off_port, chat_payload(p_long), 'back')

        # 4. 多轮历史追加与严格前缀命中：先生成一段回复，再把回复作为
        # assistant 消息发回。模板会为紧跟最后一个 user 的 assistant 补上
        # 思考块，使上一轮 prompt 成为下一轮 prompt 的严格前缀。
        history = [{'role': 'user', 'content': '你好，请记住我的名字是小明。'}]
        first = compare_chat(on_port, off_port, {'model': 'qwen', 'temperature': 0,
                                                'messages': history, 'max_completion_tokens': 16}, 'history1')
        msg = first['choices'][0]['message']
        with_assistant = history + [{'role': 'assistant', 'content': msg['content']}]
        extend = compare_chat(on_port, off_port, {'model': 'qwen', 'temperature': 0,
                                                  'messages': list(with_assistant), 'max_completion_tokens': 16}, 'history2-extend')
        assert extend['usage']['prompt_tokens'] > first['usage']['prompt_tokens']
        # 同一命中场景重复一次，覆盖上一轮 decode 残留控制块/终态保存后的第二次复用。
        repeat_extend = compare_chat(on_port, off_port, {'model': 'qwen', 'temperature': 0,
                                                         'messages': list(with_assistant), 'max_completion_tokens': 8}, 'history2-extend-repeat')
        assert repeat_extend['usage']['prompt_tokens'] == extend['usage']['prompt_tokens']
        history.append({'role': 'assistant', 'content': msg['content']})
        history.append({'role': 'user', 'content': '我叫什么名字？请简短回答。'})
        second = compare_chat(on_port, off_port, {'model': 'qwen', 'temperature': 0,
                                                  'messages': list(history), 'max_completion_tokens': 16}, 'history3')
        history.append({'role': 'assistant', 'content': second['choices'][0]['message']['content']})
        history.append({'role': 'user', 'content': '谢谢，再说一句祝福。'})
        compare_chat(on_port, off_port, {'model': 'qwen', 'temperature': 0,
                                        'messages': list(history), 'max_completion_tokens': 16}, 'history4')
        # 重复同一带 assistant 的消息也应命中。
        compare_chat(on_port, off_port, {'model': 'qwen', 'temperature': 0,
                                        'messages': list(with_assistant), 'max_completion_tokens': 8}, 'history2-repeat')

        # 5. 随机采样（固定 seed）也必须一致，重复请求重放同一 PRNG 流。
        for i in range(2):
            a = compare_chat(on_port, off_port, chat_payload('写一句关于秋天的短诗。' + str(i), temperature=0.8, seed=12345), f'seed{i}')
            assert len(chat_text(a)) > 0

        # 6. 停止序列、截断、流式。
        base = chat_payload('请从一数到五十，用中文逗号分隔。', max_completion_tokens=48)
        full = compare_chat(on_port, off_port, base, 'count')
        text = chat_text(full)
        if len(text) >= 2:
            compare_chat(on_port, off_port, dict(base, stop=text[:2]), 'stop')
        compare_chat(on_port, off_port, dict(base, max_completion_tokens=1), 'truncate')
        stream = compare_chat(on_port, off_port, dict(base, stream=True,
                                                       stream_options={'include_usage': True}), 'stream')
        # 检查 SSE 重组结果和非流式一致。
        assert chat_text(stream) == text, (chat_text(stream), text)
        assert stream['events'][-1]['usage'] == full['usage']

        # 7. Responses 和 Anthropic Messages 协议也保持状态一致（共享同一引擎）。
        r_payload = {'model': 'qwen', 'temperature': 0, 'input': '请用一句话介绍上海。', 'max_output_tokens': 24}
        compare_path(on_port, off_port, '/v1/responses', r_payload, 'responses')
        r2_payload = {'model': 'qwen', 'temperature': 0, 'input': '请用一句话介绍上海。再介绍北京。', 'max_output_tokens': 32}
        compare_path(on_port, off_port, '/v1/responses', r2_payload, 'responses extension')
        a_payload = {'model': 'qwen', 'temperature': 0, 'max_tokens': 24,
                     'messages': [{'role': 'user', 'content': '请用一句话介绍广州。'}]}
        compare_path(on_port, off_port, '/v1/messages', a_payload, 'anthropic')
        a2_payload = {'model': 'qwen', 'temperature': 0, 'max_tokens': 32,
                      'messages': [{'role': 'user', 'content': '请用一句话介绍广州。再介绍深圳。'}]}
        compare_path(on_port, off_port, '/v1/messages', a2_payload, 'anthropic extension')

        # 8. 多 slot：固定 2 个 slot 对拍，验证多会话交替、最长严格前缀、同长 MRU 与 LRU 淘汰。
        ms_on_port, ms_off_port = on_port + 4, on_port + 5
        ms_proc_on, ms_log_on = start(ms_on_port, {'WUKONG_PREFIX_STAT': '1', 'WUKONG_PREFIX_SLOTS': '2'}, extra)
        ms_log_text = ''
        ms_proc_off, ms_log_off = start(ms_off_port, {'WUKONG_NO_PREFIX_CACHE': '1', 'WUKONG_PREFIX_SLOTS': '2'}, extra)
        try:
            p_a_cold = '你好，请记住我的名字是小明。'
            p_b_cold = '你好，请记住我的名字是小红。'
            # 先用历史模板建立短终态：第一次保存 prompt.len+6 token，第二次追加
            # assistant 后 prompt.len 增长且共享已保存前缀，能直接验证命中。
            a_first = compare_chat_ports(ms_on_port, ms_off_port,
                                         {'model': 'qwen', 'temperature': 0,
                                          'messages': [{'role': 'user', 'content': p_a_cold}],
                                          'max_completion_tokens': 6}, 'multislot-hist-a')
            b_first = compare_chat_ports(ms_on_port, ms_off_port,
                                         {'model': 'qwen', 'temperature': 0,
                                          'messages': [{'role': 'user', 'content': p_b_cold}],
                                          'max_completion_tokens': 6}, 'multislot-hist-b')
            a_ext = compare_chat_ports(ms_on_port, ms_off_port,
                                       {'model': 'qwen', 'temperature': 0,
                                        'messages': [{'role': 'user', 'content': p_a_cold},
                                                     {'role': 'assistant', 'content': chat_text(a_first)}],
                                        'max_completion_tokens': 8}, 'multislot-hist-a-extend')
            b_ext = compare_chat_ports(ms_on_port, ms_off_port,
                                       {'model': 'qwen', 'temperature': 0,
                                        'messages': [{'role': 'user', 'content': p_b_cold},
                                                     {'role': 'assistant', 'content': chat_text(b_first)}],
                                        'max_completion_tokens': 8}, 'multislot-hist-b-extend')
            assert a_ext['usage']['prompt_tokens'] > a_first['usage']['prompt_tokens']
            assert b_ext['usage']['prompt_tokens'] > b_first['usage']['prompt_tokens']
            # 回到 A 扩展：A 的旧终态已与 prompt 等长/更短，需重建后再扩展命中。
            compare_chat_ports(ms_on_port, ms_off_port,
                               {'model': 'qwen', 'temperature': 0,
                                'messages': [{'role': 'user', 'content': p_a_cold},
                                             {'role': 'assistant', 'content': chat_text(a_first)},
                                             {'role': 'user', 'content': '请简短回答。'}],
                                'max_completion_tokens': 8}, 'multislot-hist-a-branch')
            # 第三个独立会话超过 N=2，必须淘汰 LRU 的 B 并保持一致。
            p_c = ('请用一百字左右介绍成都的美食和街巷。' * 4)
            compare_chat_ports(ms_on_port, ms_off_port, chat_payload(p_c), 'multislot-c-evict')
            # 再回到 B，已淘汰后重新建立缓存。
            b_again = compare_chat_ports(ms_on_port, ms_off_port,
                                         {'model': 'qwen', 'temperature': 0,
                                          'messages': [{'role': 'user', 'content': p_b_cold}],
                                          'max_completion_tokens': 6}, 'multislot-b-after-evict')
            assert b_again['usage']['prompt_tokens'] == b_first['usage']['prompt_tokens']
            # slot 数为 0 时等同于关闭复用，必须保持一致，且日志仍应保持 hit=0。
            z_on_port, z_off_port = on_port + 6, on_port + 7
            z_proc_on, z_log_on = start(z_on_port, {'WUKONG_PREFIX_SLOTS': '0', 'WUKONG_PREFIX_STAT': '1'}, extra)
            z_proc_off, z_log_off = start(z_off_port, {'WUKONG_NO_PREFIX_CACHE': '1'}, extra)
            try:
                z_first = compare_chat_ports(z_on_port, z_off_port,
                                             {'model': 'qwen', 'temperature': 0,
                                              'messages': [{'role': 'user', 'content': p_a_cold}],
                                              'max_completion_tokens': 6}, 'slots-zero-cold')
                compare_chat_ports(z_on_port, z_off_port,
                                   {'model': 'qwen', 'temperature': 0,
                                    'messages': [{'role': 'user', 'content': p_a_cold},
                                                 {'role': 'assistant', 'content': chat_text(z_first)}],
                                    'max_completion_tokens': 8}, 'slots-zero-extend')
                time.sleep(0.3)
                z_log = Path(z_log_on).read_text(errors='replace')
                assert 'PREFIX ' in z_log, ('slots=0 未输出 PREFIX 统计', z_log[-1000:])
                assert all('hit=0 ' in line for line in z_log.splitlines() if line.startswith('PREFIX ')), (
                    'slots=0 不应命中', z_log[-1000:])
            finally:
                for p in (z_proc_on, z_proc_off):
                    p.terminate()
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                for path in (z_log_on, z_log_off):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
        finally:
            try:
                ms_log_text = Path(ms_log_on).read_text(errors='replace')
            except OSError:
                ms_log_text = ''
            for p in (ms_proc_on, ms_proc_off):
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
            for path in (ms_log_on, ms_log_off):
                try:
                    os.unlink(path)
                except OSError:
                    pass

        # 9. 图片请求走 rows 路径，必须清空前缀并保持一致。
        if Image is not None and args.mmproj and Path(args.mmproj).exists():
            # 服务器的视觉编码器只在启动时传入，因此单独启动带 mmproj 的一对服务。
            v_on_port, v_off_port = on_port + 2, on_port + 3
            v_proc_on, v_log_on = start(v_on_port, {}, ('--mmproj', args.mmproj))
            v_proc_off, v_log_off = start(v_off_port, {'WUKONG_NO_PREFIX_CACHE': '1'}, ('--mmproj', args.mmproj))
            try:
                def data_url(color, fmt):
                    buf = io.BytesIO()
                    Image.new('RGB', (96, 64), color).save(buf, fmt)
                    return 'data:image/' + fmt.lower() + ';base64,' + base64.b64encode(buf.getvalue()).decode()
                red = data_url('red', 'PNG')
                blue = data_url('blue', 'JPEG')
                text_q = 'What color is the image? Answer in one English word.'
                vp = chat_payload([{'type': 'text', 'text': text_q},
                                   {'type': 'image_url', 'image_url': {'url': red}}], max_completion_tokens=12)
                # 先发一段文本请求，再发图片请求（rows 路径清前缀），再发文本请求。
                compare_chat_ports(v_on_port, v_off_port, chat_payload(p_long), 'vision-pre-text')
                va = compare_chat_ports(v_on_port, v_off_port, vp, 'vision-red')
                assert 'red' in chat_text(va).lower()
                vb = compare_chat_ports(v_on_port, v_off_port, chat_payload(p_long), 'vision-post-text')
                assert chat_text(vb) == chat_text(cold), (chat_text(vb), chat_text(cold))
            finally:
                for p in (v_proc_on, v_proc_off):
                    p.terminate()
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                for path in (v_log_on, v_log_off):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

        # 确认复用真的发生：开启服务的日志中必须出现前缀命中（spec 关闭时）。
        time.sleep(0.5)
        log_text = Path(log_on).read_text(errors='replace')
        # spec 打开时 tap 需要整段 prompt 的前向，命中会回退（hit=0），
        # 因此复用断言只在 --no-spec 下检查；输出一致性两种模式都检查。
        hits = [line for line in log_text.splitlines()
                if line.startswith('PREFIX ') and 'hit=0 ' not in line]
        if not args.no_spec:
            assert len(hits) >= 1, ('未观察到前缀命中', log_text[-4000:])
            # 多轮历史追加与图片后的文本请求也必须触发严格前缀复用。
            assert any('PREFIX hit=35 ' in line for line in hits), ('未观察到多轮历史前缀命中', log_text[-4000:])
            # 同一 prompt 再次请求时旧终态比 prompt 长，从零重算并覆盖终态。
            assert any('PREFIX hit=0 saved=52 prompt=45' in line for line in log_text.splitlines()), (
                '重复命中场景未观察到命中后再次从零重算', log_text[-4000:])
            assert 'PREFIX ' in log_text, ('未输出 PREFIX 统计', log_text[-2000:])
        else:
            ms_hits = [line for line in ms_log_text.splitlines()
                       if line.startswith('PREFIX ') and 'hit=0 ' not in line]
            assert len(ms_hits) >= 2, ('两槽模式未观察到多个历史前缀命中', ms_log_text[-4000:])
            assert any('hit=25 ' in line for line in ms_hits), ('两槽历史扩展未命中 25 前缀', ms_log_text[-4000:])
            assert sum(1 for line in ms_hits if 'hit=25 ' in line) >= 2, (
                '两槽模式未观察到两次历史命中', ms_log_text[-4000:])
        print(f'前缀复用开关两种构建的 HTTP 对拍一致，观察到 {len(hits)} 次命中；覆盖冷启动、重复、扩展、分叉、'
              '短提示、多轮、随机采样、停止/截断/流式、Responses/Anthropic 协议、多 slot 与图片路径。')
    finally:
        for p in (proc_on, proc_off):
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        for path in (log_on, log_off):
            try:
                os.unlink(path)
            except OSError:
                pass


def compare_chat_ports(on, off, payload, label):
    return compare_chat(on, off, payload, label)


if __name__ == '__main__':
    main()
