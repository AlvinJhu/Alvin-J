// 台指選擇權期限結構與偏斜（2016 起）——在期交所網頁（https://www.taifex.com.tw/ 任一頁）的瀏覽器主控台執行。
// 雲端連不到期交所，所以在使用者電腦的內建瀏覽器裡同源 POST /cht/3/optDataDown（down_type=1, TXO, 每次一個月），
// 用「結算價」以 Black-76 反推各履約價 IV（價外：K<F 用賣權、K≥F 用買權），F 由買賣權平價（|C−P| 最小履約價）求得，r=1%。
// 只用月選；近月＝距結算（第三個週三）≥5 個營業日的第一個月選，次月＝下一個。
// 每日輸出 m_*（近月）、n_*（次月）：T、F、n（有效履約價數）、iv90/95/100/105/110（K/F 內插）、p25/c25（25-delta 賣權/買權 IV）
// 用法：貼上本檔 → await runAll(2016, 2026) → copy(toCSV(RES)) 存成 data/ext/txo_termskew_daily.csv
const N = x => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989423 * Math.exp(-x * x / 2); const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return x > 0 ? 1 - p : p };
const b76 = (F, K, T, s, cp, r) => { const sq = s * Math.sqrt(T), d1 = (Math.log(F / K) + sq * sq / 2) / sq, d2 = d1 - sq, df = Math.exp(-r * T); return cp == "C" ? df * (F * N(d1) - K * N(d2)) : df * (K * N(-d2) - F * N(-d1)) };
const ivx = (p, F, K, T, cp, r) => { const intr = Math.max(0, cp == "C" ? F - K : K - F) * Math.exp(-r * T); if (!(p > intr + 1e-6)) return NaN; let lo = 0.005, hi = 3; if (b76(F, K, T, hi, cp, r) < p) return NaN; for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (b76(F, K, T, m, cp, r) > p) hi = m; else lo = m } return (lo + hi) / 2 };
const thirdWed = ym => { const y = +ym.slice(0, 4), m = +ym.slice(4, 6); const d = new Date(Date.UTC(y, m - 1, 1)); return new Date(Date.UTC(y, m - 1, 1 + (3 - d.getUTCDay() + 7) % 7 + 14)) };
const bdays = (a, b) => { let n = 0; const d = new Date(a); d.setUTCDate(d.getUTCDate() + 1); while (d <= b) { const w = d.getUTCDay(); if (w > 0 && w < 6) n++; d.setUTCDate(d.getUTCDate() + 1) } return n };
const interp = (xs, ys, x) => { for (let i = 0; i < xs.length - 1; i++) if (xs[i] <= x && x <= xs[i + 1]) { const w = (x - xs[i]) / (xs[i + 1] - xs[i]); return ys[i] + w * (ys[i + 1] - ys[i]) } return NaN };
function smile(C, P, T, r) {
  const Ks = [...new Set([...C.keys(), ...P.keys()])].sort((a, b) => a - b); let best = null;
  for (const k of Ks) if (C.get(k) > 0 && P.get(k) > 0) { const d = Math.abs(C.get(k) - P.get(k)); if (!best || d < best[1]) best = [k, d] }
  if (!best) return null; const k0 = best[0], F = k0 + Math.exp(r * T) * (C.get(k0) - P.get(k0));
  const ks = [], iv = [], dl = [];
  for (const k of Ks) {
    if (k < 0.75 * F || k > 1.25 * F) continue; const cp = k < F ? "P" : "C"; const p = (cp == "C" ? C : P).get(k); if (!(p > 0.1)) continue;
    const v = ivx(p, F, k, T, cp, r); if (!isFinite(v)) continue; ks.push(k / F); iv.push(v);
    const sq = v * Math.sqrt(T); dl.push(N((Math.log(F / k) + sq * sq / 2) / sq));  // 買權 delta（未折現）
  }
  const o = { T: +T.toFixed(5), F: +F.toFixed(1), n: ks.length };
  for (const m of [0.9, 0.95, 1, 1.05, 1.1]) o["iv" + Math.round(m * 100)] = +interp(ks, iv, m).toFixed(5);
  const rd = dl.map((d, i) => [d, iv[i]]).sort((a, b) => a[0] - b[0]); const xs = rd.map(a => a[0]), ys = rd.map(a => a[1]);
  o.c25 = +interp(xs, ys, 0.25).toFixed(5); o.p25 = +interp(xs, ys, 0.75).toFixed(5);  // 買權 delta 0.75 ＝ 賣權 delta −0.25
  return o;
}
async function doMonth(y, m) {
  const mm = String(m).padStart(2, "0"), a = `${y}/${mm}/01`, b = `${y}/${mm}/${new Date(Date.UTC(y, m, 0)).getUTCDate()}`;
  let t = null;
  for (let k = 0; k < 4 && !t; k++) {
    try { const r = await fetch("/cht/3/optDataDown", { method: "POST", body: new URLSearchParams({ down_type: "1", commodity_id: "TXO", commodity_id2: "", queryStartDate: a, queryEndDate: b }) }); const buf = await r.arrayBuffer(); if (r.status == 200 && buf.byteLength > 500) t = new TextDecoder("big5").decode(buf) } catch (e) { }
    if (!t) await new Promise(s => setTimeout(s, 4000 * (k + 1)));
  }
  if (!t) return { fail: `${y}-${m}` };
  const L = t.split("\n"), h = L[0].split(",").map(s => s.trim()), ix = n => h.indexOf(n);
  const iD = ix("交易日期"), iC = ix("契約"), iY = ix("到期月份(週別)"), iK = ix("履約價"), iP = ix("買賣權"), iS = ix("結算價"), iT = ix("交易時段");
  const days = {};
  for (let i = 1; i < L.length; i++) {
    const f = L[i].split(","); if (f.length < 10 || f[iC].trim() != "TXO" || f[iT].trim() != "一般") continue;
    const ym = f[iY].trim(); if (!/^\d{6}$/.test(ym)) continue; const s = parseFloat(f[iS]); if (!(s > 0)) continue;
    const d = f[iD].trim(); (days[d] ??= {}); (days[d][ym] ??= { C: new Map(), P: new Map() }); days[d][ym][f[iP].includes("買") ? "C" : "P"].set(parseFloat(f[iK]), s);
  }
  const out = [], r = 0.01;
  for (const d of Object.keys(days).sort()) {
    const day = new Date(Date.UTC(+d.slice(0, 4), +d.slice(5, 7) - 1, +d.slice(8, 10)));
    const ex = Object.keys(days[d]).map(ym => [ym, thirdWed(ym)]).filter(e => e[1] > day && bdays(day, e[1]) >= 5).sort((a, b) => a[1] - b[1]).slice(0, 2);
    if (ex.length < 2) continue; const row = { date: d };
    ex.forEach((e, j) => { const T = ((e[1] - day) / 864e5) / 365, s = smile(days[d][e[0]].C, days[d][e[0]].P, T, r); if (s) for (const k in s) row[(j ? "n_" : "m_") + k] = s[k]; row[(j ? "n_" : "m_") + "ym"] = e[0] });
    out.push(row);
  }
  return out;
}
var RES = [], FAILS = [];
async function runAll(y0, y1) { for (let y = y0; y <= y1; y++) for (let m = 1; m <= 12; m++) { const o = await doMonth(y, m); if (o.fail) FAILS.push(o.fail); else RES.push(...o); await new Promise(s => setTimeout(s, 800)) } }
const COLS = ["date", ...["m_", "n_"].flatMap(p => ["ym", "T", "F", "n", "iv90", "iv95", "iv100", "iv105", "iv110", "p25", "c25"].map(k => p + k))];
const toCSV = R => [COLS.join(","), ...R.map(r => COLS.map(c => r[c] ?? "").join(","))].join("\n");
