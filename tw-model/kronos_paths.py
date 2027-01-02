"""
用 Kronos（Shi et al., 2025, arXiv:2508.02739）產生加權指數未來 20 個交易日的 K 棒路徑
- 官方 predict() 會把多條路徑平均掉；這裡保留每一條路徑，並用 KV cache 加速（CPU 可逐日回測），
  --selftest 會以貪婪解碼逐值對照官方程式
- 只用 t 日收盤前（含）的 L 根日 K 預測 t+1..t+20。L=90 為官方日 K 微調設定，L=400 為官方 README 範例
需要：git clone https://github.com/shiyu-coder/Kronos，環境變數 KRONOS_DIR 指向該資料夾
用法：python kronos_paths.py --model small --cfg range --start 2022-07-01 --out paths.npz [--shard 0/4] [--threads 1]
"""
import os, sys, argparse
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
_argv = sys.argv; sys.argv = sys.argv[:1]
import model as M  # tw-model/model.py
sys.argv = _argv
_tw = sys.modules.pop("model")  # Kronos 的套件也叫 model，載入前先讓出名稱
sys.path.insert(0, os.environ.get("KRONOS_DIR", os.path.expanduser("~/kronos")))
from model.kronos import Kronos, KronosTokenizer, KronosPredictor, calc_time_stamps, sample_from_logits
sys.modules["model"] = _tw

H = 20
CFG = {"range": dict(T=1.0, top_p=1.0),   # 原始機率分布，評估區間
       "point": dict(T=0.6, top_p=0.9)}   # 論文表 6 的價格／報酬預測設定，評估方向
REPO = {"mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k"),
        "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base"),
        "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base")}
COLS = ["open", "high", "low", "close", "volume", "amount"]

def bars():
    """證交所日 K＋成交股數、成交金額。"""
    df = M.load()[["open", "high", "low", "close"]].copy(); v, a = {}, {}
    for r in M.jl("turnover.jsonl"):
        for x in r["j"].get("data", []): v[M.roc(x[0])] = M.num(x[1]); a[M.roc(x[0])] = M.num(x[2])
    df["volume"], df["amount"] = pd.Series(v), pd.Series(a)
    df[["volume", "amount"]] = df[["volume", "amount"]].ffill()
    return df.dropna()

# ---------- KV cache：共用前綴（1 份）＋各路徑自己的後綴 ----------
def _rot(x, pos, inv):
    f = pos[:, None].float() * inv[None]; e = torch.cat((f, f), -1); a, b = x.chunk(2, -1)
    return x * e.cos() + torch.cat((-b, a), -1) * e.sin()

def _split(x, h): return x.view(x.shape[0], x.shape[1], h, -1).transpose(1, 2)

def prefix(layers, x):
    """x: (1, L, D)，回傳輸出與每層 (K, V)"""
    cache = []
    for b in layers:
        at = b.self_attn; z = b.norm1(x); pos = torch.arange(x.shape[1])
        q, k, v = (_split(p(z), at.n_heads) for p in (at.q_proj, at.k_proj, at.v_proj))
        q, k = _rot(q, pos, at.rotary.inv_freq), _rot(k, pos, at.rotary.inv_freq)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(x.shape)
        x = x + at.out_proj(o); x = x + b.ffn(b.norm2(x)); cache.append((k, v))
    return x, cache

def _attend(q, kp, vp, ks, vs, mask=None):
    """q (S,h,m,d)；前綴 kp/vp (1,h,L,d) 所有路徑共用；後綴 ks/vs (S,h,n,d)"""
    S, h, m, d = q.shape
    a = (q.transpose(0, 1).reshape(1, h, S * m, d) @ kp.transpose(-1, -2)).view(h, S, m, -1).transpose(0, 1)
    b = q @ ks.transpose(-1, -2)
    if mask is not None: b = b.masked_fill(~mask, float("-inf"))
    w = torch.softmax(torch.cat((a, b), -1) / d ** .5, -1); L = kp.shape[2]
    o = (w[..., :L].transpose(0, 1).reshape(1, h, S * m, L) @ vp).view(h, S, m, d).transpose(0, 1) + w[..., L:] @ vs
    return o.transpose(1, 2).reshape(S, m, h * d)

def suffix(layers, x, cache, state):
    """x: (S, m, D) 接在前綴之後；state 為各層已生成的 (K, V)"""
    S, m, _ = x.shape
    for i, b in enumerate(layers):
        at = b.self_attn; z = b.norm1(x); kp, vp = cache[i]; n0 = state[i][0].shape[2] if state[i] else 0
        pos = torch.arange(kp.shape[2] + n0, kp.shape[2] + n0 + m)
        q, k, v = (_split(p(z), at.n_heads) for p in (at.q_proj, at.k_proj, at.v_proj))
        q, k = _rot(q, pos, at.rotary.inv_freq), _rot(k, pos, at.rotary.inv_freq)
        if state[i]: k, v = torch.cat((state[i][0], k), 2), torch.cat((state[i][1], v), 2)
        state[i] = (k, v)
        mask = torch.ones(m, n0 + m, dtype=torch.bool).tril(n0) if m > 1 else None
        x = x + at.out_proj(_attend(q, kp, vp, k, v, mask)); x = x + b.ffn(b.norm2(x))
    return x

@torch.no_grad()
def simulate(tok, net, x, stamp, S, T, top_p, top_k=0, h=H):
    """x: (L, 6) 標準化後；stamp: (L+h, 5)。回傳 (S, h, 6) 標準化路徑"""
    L = len(x); s1, s2 = tok.encode(x[None], half=True); te = net.time_emb(stamp[None].float())
    y, cache = prefix(net.transformer, net.embedding([s1, s2]) + te[:, :L]); ctx = net.norm(y)
    ca = net.dep_layer.cross_attn; nh = ca.n_heads
    ckp, cvp = _split(ca.k_proj(ctx), nh), _split(ca.v_proj(ctx), nh)  # 官方推論時 q_len=1，key 不旋轉
    last = ctx[:, -1:].expand(S, 1, -1); state = [None] * len(net.transformer); cks = cvs = None; g1, g2 = [], []
    for i in range(h):
        a = sample_from_logits(net.head(last[:, -1]), temperature=T, top_k=top_k, top_p=top_p)
        q = _split(ca.q_proj(net.embedding.emb_s1(a)), nh)
        if cks is None: e = q.new_zeros(S, nh, 0, q.shape[-1]); o = _attend(q, ckp, cvp, e, e)
        else: o = _attend(q, ckp, cvp, cks, cvs)
        b = sample_from_logits(net.head.cond_forward(net.dep_layer.norm(last + ca.out_proj(o)))[:, -1], temperature=T, top_k=top_k, top_p=top_p)
        g1.append(a); g2.append(b)
        if i == h - 1: break
        z = suffix(net.transformer, net.embedding([a, b]) + te[:, L + i:L + i + 1], cache, state); last = net.norm(z)
        k, v = _split(ca.k_proj(last), nh), _split(ca.v_proj(last), nh)
        cks, cvs = (k, v) if cks is None else (torch.cat((cks, k), 2), torch.cat((cvs, v), 2))
    enc = lambda p, r: tok.post_quant_embed(tok.indices_to_bits([p, r], half=True))
    y, dc = prefix(tok.decoder, enc(s1, s2)); rec = tok.head(y[0, -1])  # 今天這根 K 棒經 tokenizer 還原後的值
    return tok.head(suffix(tok.decoder, enc(torch.cat(g1, 1), torch.cat(g2, 1)), dc, [None] * len(tok.decoder))), rec

def stamps(idx): return torch.from_numpy(calc_time_stamps(pd.Series(idx)).values.astype(np.int64))

def forecast(tok, net, df, i, fut, S, cfg, L=90, seed=0):
    """用第 i 列（含）以前的 K 棒，模擬 fut 這些日期；回傳 (S, H, 4) 的 OHLC 價格與今收的還原值"""
    w = df[COLS].values[i - L + 1:i + 1].astype(np.float32); mu, sd = w.mean(0), w.std(0) + 1e-5
    x = torch.from_numpy(np.clip((w - mu) / sd, -5, 5)); torch.manual_seed(seed * 100003 + i)
    p, rec = simulate(tok, net, x, stamps(df.index[i - L + 1:i + 1].append(fut)), S, **cfg)
    p, rec = p.numpy() * sd + mu, float((rec.numpy() * sd + mu)[3])
    p = p[..., :4]  # 修正成合法 K 棒：高點不低於開收、低點不高於開收
    p[..., 1] = p.max(-1); p[..., 2] = p.min(-1); return p, rec

def get(name):
    r, t = REPO[name]
    return KronosTokenizer.from_pretrained(os.environ.get("KRONOS_TOK", t)).eval(), Kronos.from_pretrained(os.environ.get("KRONOS_NET", r)).eval()

def selftest(tok, net, df, L):
    """貪婪解碼（top_k=1）逐值對照官方 KronosPredictor"""
    i = len(df) - H - 1; w = df.iloc[i - L + 1:i + 1]; fut = df.index[i + 1:i + 1 + H]
    ref = KronosPredictor(net, tok, device="cpu").predict(w[COLS], pd.Series(w.index), pd.Series(fut), H, T=1.0, top_k=1, top_p=1.0, verbose=False)
    v = w[COLS].values.astype(np.float32); mu, sd = v.mean(0), v.std(0) + 1e-5
    x = torch.from_numpy(np.clip((v - mu) / sd, -5, 5))
    p = simulate(tok, net, x, stamps(w.index.append(fut)), 3, 1.0, 1.0, top_k=1)[0].numpy() * sd + mu
    e = np.abs(p[..., :4] / ref.values[None, :, :4] - 1).max(); print(f"selftest 與官方最大相對誤差 {e:.2e}"); assert e < 1e-4

def main():
    a = argparse.ArgumentParser(); a.add_argument("--model", default="small"); a.add_argument("--cfg", default="range")
    a.add_argument("--start", default="2022-07-01"); a.add_argument("--samples", type=int, default=200); a.add_argument("--out", default="paths.npz")
    a.add_argument("--lookback", type=int, default=90); a.add_argument("--shard", default="0/1"); a.add_argument("--threads", type=int, default=1); a.add_argument("--selftest", action="store_true")
    a = a.parse_args(); torch.set_num_threads(a.threads)
    df = bars(); tok, net = get(a.model)
    if a.selftest: return selftest(tok, net, df, a.lookback)
    k, n = map(int, a.shard.split("/")); ids = [i for i in range(a.lookback, len(df) - 1) if df.index[i] >= pd.Timestamp(a.start)][k::n]
    out, rec = [], []
    for c, i in enumerate(ids):
        fut = df.index[i + 1:i + 1 + H]
        if len(fut) < H: fut = fut.append(pd.bdate_range(fut[-1] + pd.Timedelta(days=1), periods=H - len(fut)))
        p, r0 = forecast(tok, net, df, i, fut, a.samples, CFG[a.cfg], a.lookback); out.append(p.astype(np.float32)); rec.append(r0)
        if c % 50 == 0: print(k, c, len(ids), flush=True)
    np.savez(a.out, dates=df.index[ids].values, paths=np.stack(out), recon=np.array(rec))

if __name__ == "__main__": main()
