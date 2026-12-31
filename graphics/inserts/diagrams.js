// Explainer diagrams, drawn by a pen over the dimmed archive clip. Each returns timed steps in viewBox units.
// Our own drawings of well-known concepts; the idea's author is credited on the frame (D.credit).
// Labels are Egyptian business Ammia; English terms stay as business people say them.
// Timing: every step that illustrates a spoken word reads its time with T(D, key, default); the pipeline fills
// D.beats from the transcript so nothing appears before the presenter says it. Defaults are for previews only.

function T(D, k, d) { return D.beats && D.beats[k] != null ? +D.beats[k] : d; }
function credit(W, H, D, t) {
  return D.credit ? [{ k: "text", x: W - 40, y: H - 30, s: D.credit, size: H > W ? 26 : 22, font: "Typewriter", bold: false, anchor: "end", dim: true, t }] : [];
}
function needCredit(D, what) { if (!D.credit) throw new Error(`${what}: shows a figure, needs data.credit (its source)`); }
function heading(W, V, D, ar, en, t, y) {
  return [{ k: "text", x: W / 2, y: y ?? (V ? 200 : 100), s: D.title || ar, size: V ? 56 : 52, t },
          { k: "text", x: W / 2, y: (y ?? (V ? 200 : 100)) + (V ? 50 : 46), s: en, size: 26, font: "Typewriter", bold: false, dim: true, t: t + .15 }];
}

// Draw in full-HD design units, then fit to the board (1600x900 or 900x1500). Sizes stay as written.
function fit(S, sx, sy) {
  const sp = (path) => { let i = 0; return path.replace(/-?\d+(\.\d+)?/g, (n) => (i++ % 2 ? +n * sy : +n * sx).toFixed(1)); };
  return S.map((o) => {
    const q = { ...o };
    if (q.x != null) q.x *= sx; if (q.y != null) q.y *= sy;
    if (q.c) q.c = [q.c[0] * sx, q.c[1] * sy];
    if (q.r != null && q.k === "circle") q.r *= Math.min(sx, sy);
    if (q.p) q.p = q.p.map((v, i) => v * (i % 2 ? sy : sx));
    if (q.path) q.path = sp(q.path);
    return q;
  });
}

// Small pen drawings for phone-size boards: [path, ...] around (x, y), about 420 wide. Only M, L and Q (see fit).
const ART = {
  film(x, y) {                                       // a strip of film: three frames, sprocket holes
    const o = [`M${x - 230} ${y - 115} L${x + 230} ${y - 115} L${x + 230} ${y + 115} L${x - 230} ${y + 115} Z`];
    let h = "";
    for (let i = 0; i < 9; i++) for (const sy of [-96, 74]) { const a = x - 214 + i * 50; h += `M${a} ${y + sy} L${a + 24} ${y + sy} L${a + 24} ${y + sy + 22} L${a} ${y + sy + 22} Z `; }
    let f = "";
    for (let i = 0; i < 3; i++) { const a = x - 212 + i * 146; f += `M${a} ${y - 58} L${a + 132} ${y - 58} L${a + 132} ${y + 58} L${a} ${y + 58} Z `; }
    return o.concat(h.trim(), f.trim());
  },
  face(x, y) {
    let e = ""; for (let i = 0; i <= 40; i++) { const a = i / 40 * 6.283; e += `${i ? "L" : "M"}${(x + Math.cos(a) * 118).toFixed(1)} ${(y + Math.sin(a) * 150).toFixed(1)} `; }
    return [e.trim(), `M${x - 70} ${y - 38} Q${x - 46} ${y - 62} ${x - 22} ${y - 38} M${x + 22} ${y - 38} Q${x + 46} ${y - 62} ${x + 70} ${y - 38} M${x} ${y - 14} Q${x + 16} ${y + 22} ${x - 6} ${y + 26}`,
            `M${x - 52} ${y + 66} Q${x} ${y + 112} ${x + 52} ${y + 66}`];
  },
  photo(x, y) {
    return [`M${x - 170} ${y - 145} L${x + 170} ${y - 145} L${x + 170} ${y + 150} L${x - 170} ${y + 150} Z`,
            `M${x - 142} ${y - 118} L${x + 142} ${y - 118} L${x + 142} ${y + 88} L${x - 142} ${y + 88} Z`,
            `M${x - 142} ${y + 60} L${x - 60} ${y - 40} L${x} ${y + 30} L${x + 50} ${y - 20} L${x + 142} ${y + 66} M${x + 60} ${y - 78} Q${x + 100} ${y - 100} ${x + 104} ${y - 62} Q${x + 80} ${y - 30} ${x + 60} ${y - 78}`];
  },
  screen(x, y) {
    return [`M${x - 215} ${y - 140} L${x + 215} ${y - 140} L${x + 215} ${y + 105} L${x - 215} ${y + 105} Z`,
            `M${x - 192} ${y - 118} L${x + 192} ${y - 118} L${x + 192} ${y + 82} L${x - 192} ${y + 82} Z M${x} ${y + 105} L${x} ${y + 145} M${x - 90} ${y + 148} L${x + 90} ${y + 148}`,
            `M${x - 34} ${y - 62} L${x + 48} ${y - 18} L${x - 34} ${y + 28} Z`];
  },
};
// `parallel` on a phone, one shared thing: a drawing above, the shared word circled in the middle, a drawing below
function pairTall(W0, H0, D) {
  const W = 1080, H = 1920, S = [], w = D.rows[0], x = W / 2;
  const tm = T(D, "m0", .8), tr = T(D, "r0", tm + .8), tl = T(D, "l0", tr + 1);
  const draw = (name, y, t, red) => ART[name](x, y).forEach((path, i) => S.push({ k: "path", path, t: t + i * .28, dur: .4, w: red ? 6 : 6, red }));
  draw(D.right_art, 240, .1, false);
  S.push({ k: "text", x, y: 545, s: D.right, size: 96, t: .25 });
  S.push({ k: "text", x, y: 655, s: w.r, size: 64, dim: true, t: tr });
  const my = 965; let e = "";
  for (let i = 0; i <= 44; i++) { const a = -1.9 + i / 40 * 6.283, r = 1 + .02 * Math.sin(i * 2.1); e += `${i ? "L" : "M"}${(x + Math.cos(a) * 330 * r).toFixed(1)} ${(my - 26 + Math.sin(a) * 125 * r).toFixed(1)} `; }
  S.push({ k: "text", x, y: my, s: w.mid, size: 118, red: true, t: tm });
  if (w.en) S.push({ k: "text", x, y: my + 56, s: w.en, size: 34, font: "Typewriter", bold: false, dim: true, t: tm + .15 });
  S.push({ k: "path", path: e.trim(), t: tm + .5, dur: .5, red: true, w: 6 });
  S.push({ k: "arrow", p: [x, 710, x, 795], t: tr + .1, dur: .25, w: 5 }, { k: "arrow", p: [x, 1170, x, 1092], t: tl, dur: .25, w: 5 });
  draw(D.left_art, 1562, Math.min(tl, T(D, "close", tl)) - .1, false);
  S.push({ k: "text", x, y: 1285, s: D.left, size: 96, t: tl - .1 });
  S.push({ k: "text", x, y: 1385, s: w.l, size: 64, dim: true, t: tl + .15 });
  if (D.close) {
    const tc = T(D, "close", tl + .8);
    S.push({ k: "text", x, y: 1822, s: D.close, size: 76, red: true, t: tc });
    S.push({ k: "line", p: [W * .28, 1850, W * .72, 1850], t: tc + .3, dur: .35, red: true, w: 6 });
  }
  return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, .8));
}

const DIAGRAMS = {
  // The napkin: a triangle between three cities (rows: «رسم مثلث», then each city as it is named)
  napkin(W, H, V, D) {
    const S = [], c = V ? [W / 2, 720] : [W / 2, 500], r = V ? 280 : 300;
    const tri = [[c[0], c[1] - r * .9], [c[0] + r * 1.05, c[1] + r * .62], [c[0] - r * 1.05, c[1] + r * .62]];
    const names = D.cities || ["دالاس", "هيوستن", "سان أنطونيو"], keys = ["city0", "city1", "city2"];
    const tt = T(D, "triangle", .4);
    tri.forEach((p, i) => { const q = tri[(i + 1) % 3]; S.push({ k: "line", p: [...p, ...q], t: tt + i * .3, dur: .35, w: 5 }); });
    tri.forEach((p, i) => {
      const t = Math.max(T(D, keys[i], tt + 1.2 + i * .5), tt + .9);
      S.push({ k: "dot", c: p, r: 14, red: true, t });
      S.push({ k: "text", x: p[0] + (V ? 0 : i === 1 ? 30 : i === 2 ? -30 : 0), y: p[1] + (i === 0 ? -40 : 72), s: names[i], size: V ? 58 : 46,
               anchor: V || i === 0 ? "middle" : i === 1 ? "start" : "end", t });   // 9:16: under each corner, inside the frame
    });
    if (D.caption) S.push({ k: "text", x: c[0], y: V ? 1240 : H - 70, s: D.caption, size: V ? 42 : 34, bold: false, font: "AmiriR", dim: true, t: T(D, "caption", tt + 3) });
    return S.concat(credit(W, H, D, tt + .5));
  },

  // Not other airlines: «شركات الطيران» struck, then the real rivals written under it
  rivals(W, H, V, D) {
    const S = [], y1 = V ? 620 : 380, y2 = V ? 900 : 600;
    S.push({ k: "text", x: W / 2, y: V ? 330 : 170, s: D.title || "هننافس مين؟", size: V ? 52 : 48, dim: true, t: .2 });
    const ta = T(D, "airlines", .5);
    S.push({ k: "text", id: "air", x: W / 2, y: y1, s: D.not || "شركات الطيران", size: V ? 76 : 80, t: ta });
    S.push({ k: "strike", of: "air", t: T(D, "no", ta + .6), dur: .4 });
    S.push({ k: "text", x: W / 2, y: y2, s: D.yes || "الأتوبيس والعربية", size: V ? 76 : 80, red: true, t: T(D, "rivals", 2.0) });
    S.push({ k: "line", p: [W / 2 - 170, y2 + 40, W / 2 + 170, y2 + 40], t: T(D, "rivals", 2.0) + .3, dur: .4, red: true, w: 5 });
    return S.concat(credit(W, H, D, 1));
  },

  // Trade-offs: each «لأ» lands only when it is said (beats q0..q3 for the item, no0..no3 for its «لأ»)
  trade_offs(W, H, V, D) {
    const S = [];
    const rows = D.rows || [["وجبات؟", "تسالي بس"], ["كراسي محجوزة؟", "اللي ييجي الأول يقعد الأول"],
                            ["مطارات كبيرة؟", "مطارات جانبية"], ["درجة أولى؟", "كله درجة واحدة"]];
    S.push(...heading(W, V, D, "ساوث ويست قالت «لأ»", "Trade-offs", .1));
    const top = V ? 420 : 270, gap = V ? 250 : 155, xr = V ? W - 120 : W * 0.68, xn = V ? 150 : W * 0.40;
    rows.forEach(([q, a], i) => {
      const y = top + i * gap, tq = T(D, `q${i}`, .6 + i * 1.2), tn = Math.max(T(D, `no${i}`, tq + .6), tq + .15);
      S.push({ k: "text", id: `q${i}`, x: xr, y, s: q, size: V ? 48 : 46, anchor: "end", t: tq });
      S.push({ k: "strike", of: `q${i}`, t: tn, dur: .3 });
      S.push({ k: "text", x: xn, y, s: "لأ", size: 62, red: true, t: tn + .05 });
      if (a) S.push({ k: "text", x: V ? xr : xn - 70, y: V ? y + 74 : y, s: a, size: 34, bold: false, font: "AmiriR", dim: true,
                      anchor: "end", t: T(D, `a${i}`, tn + .4) });
    });
    return S.concat(credit(W, H, D, .5));
  },

  // The 10-minute turn: a clock face, each step on its words, then the stamp
  clock10(W, H, V, D) {
    needCredit(D, "clock10");
    const S = [], c = V ? [W / 2, 620] : [W * .5, 500], R = V ? 230 : 250;
    const steps = D.steps || ["الركاب ينزلوا", "الشنط", "التنضيف", "ركاب جداد", "إقلاع"];
    S.push(...heading(W, V, D, "الطيارة على الأرض", "10-minute turn", .1, V ? 220 : 70));
    const t0 = T(D, "clock", .4);
    S.push({ k: "circle", c, r: R, t: t0, dur: .6, w: 5 });
    for (let i = 0; i < 12; i++) {           // hour ticks
      const a = i / 12 * 6.283;
      S.push({ k: "line", p: [c[0] + Math.sin(a) * R * .88, c[1] - Math.cos(a) * R * .88, c[0] + Math.sin(a) * R * .96, c[1] - Math.cos(a) * R * .96], t: t0 + .4, dur: .2, w: 3, amp: 0 });
    }
    // the 10 minutes: a red wedge from 12 to 2, drawn as each step is said
    steps.forEach((s, i) => {
      const t = T(D, `s${i}`, t0 + .9 + i * .7);
      // the list of steps: right of the clock (16:9) or under it (9:16)
      const tx = V ? W / 2 + 200 : c[0] - R - 90, ty = V ? c[1] + R + 110 + i * 62 : c[1] - R + 60 + i * 92;
      S.push({ k: "text", x: tx, y: ty, s: `${"١٢٣٤٥٦٧٨"[i]}. ${s}`, size: V ? 34 : 38, anchor: "end", t });
      // the 10 minutes fill in on the dial, one slice per step
      const a1 = i / steps.length * (Math.PI / 3), a2 = (i + 1) / steps.length * (Math.PI / 3), rr = R * .72;
      S.push({ k: "path", path: `M${c[0] + Math.sin(a1) * rr} ${c[1] - Math.cos(a1) * rr} A${rr} ${rr} 0 0 1 ${c[0] + Math.sin(a2) * rr} ${c[1] - Math.cos(a2) * rr}`,
               t, dur: .4, red: true, w: 12 });
    });
    const ts = T(D, "ten", t0 + .9 + steps.length * .7);
    S.push({ k: "line", p: [c[0], c[1], c[0], c[1] - R * .72], t: t0 + .3, dur: .3, w: 5, amp: 0 });
    S.push({ k: "line", p: [c[0], c[1], c[0] + Math.sin(Math.PI / 3) * R * .6, c[1] - Math.cos(Math.PI / 3) * R * .6], t: ts - .3, dur: .3, red: true, w: 6, amp: 0 });
    S.push({ k: "text", x: V ? c[0] : c[0] + R + 70, y: V ? c[1] - R - 60 : c[1] - 10, s: D.stamp || "١٠ دقايق", size: V ? 70 : 76, red: true, anchor: V ? "middle" : "start", t: ts });
    if (D.others !== false) S.push({ k: "text", x: V ? c[0] : c[0] + R + 70, y: V ? c[1] + R + 450 : c[1] + 70, s: D.others || "الباقيين: ساعة على الأقل", size: 34, bold: false, font: "AmiriR", dim: true,
                                     anchor: V ? "middle" : "start", t: T(D, "others", ts + 1) });
    return S.concat(credit(W, H, D, t0 + .5));
  },

  // One plane type: a 737 outline, then the same plane again and again
  fleet737(W, H, V, D) {
    const S = [];
    const plane = (x, y, s) =>   // side view, nose to the left
      `M${x - 150 * s} ${y} Q${x - 165 * s} ${y - 14 * s} ${x - 130 * s} ${y - 20 * s} L${x + 120 * s} ${y - 22 * s} L${x + 160 * s} ${y - 70 * s} L${x + 180 * s} ${y - 70 * s} ` +
      `L${x + 170 * s} ${y - 18 * s} L${x + 175 * s} ${y + 2 * s} L${x - 140 * s} ${y + 10 * s} Q${x - 160 * s} ${y + 6 * s} ${x - 150 * s} ${y} ` +
      `M${x - 20 * s} ${y + 2 * s} L${x + 40 * s} ${y + 40 * s} L${x + 62 * s} ${y + 40 * s} L${x + 40 * s} ${y + 4 * s}`;
    const t0 = T(D, "plane", .3), cy = V ? 600 : 380;
    S.push({ k: "path", path: plane(W / 2, cy, V ? 2.0 : 2.2), t: t0, dur: 1.0, w: 5 });
    S.push({ k: "text", x: W / 2, y: cy + (V ? 170 : 170), s: D.label || "Boeing 737", size: V ? 54 : 56, font: "Typewriter", bold: false, t: t0 + .6 });
    const n = V ? 6 : 8, tc = T(D, "copies", t0 + 1.6), y2 = V ? 1060 : 700;
    for (let i = 0; i < n; i++) {
      const col = V ? i % 3 : i, row = V ? Math.floor(i / 3) : 0;
      const x = V ? W * (.2 + col * .3) : W * (.08 + col * .12);
      S.push({ k: "path", path: plane(x, y2 + row * 170, V ? .55 : .45), t: tc + i * .12, dur: .35, w: 3, red: i === 0 });
    }
    if (D.caption) S.push({ k: "text", x: W / 2, y: V ? 1420 : H - 60, s: D.caption, size: 34, bold: false, font: "AmiriR", dim: true, t: tc + n * .12 + .2 });
    return S.concat(credit(W, H, D, t0 + .5));
  },

  // Hub-and-Spoke vs Point-to-Point (beats: hub, transit, p2p, storm)
  hub_vs_p2p(W, H, V, D) {
    const S = [];
    const panel = (cx, cy, r, title, en, t) => [
      { k: "text", x: cx, y: cy - r - 130, s: title, size: V ? 50 : 46, t },
      { k: "text", x: cx, y: cy - r - 86, s: en, size: 26, font: "Typewriter", bold: false, dim: true, t: t + .15 },
    ];
    const c1 = V ? [W / 2, 470] : [W * 0.27, 520], c2 = V ? [W / 2, 1150] : [W * 0.73, 520], r = V ? 220 : 240;
    const th = T(D, "hub", .2);
    S.push(...panel(...c1, r, "المطار المحوري", "Hub-and-Spoke", th));
    const cities = [0, 1, 2, 3, 4, 5].map((i) => [c1[0] + r * Math.cos(i / 6 * 6.283 - 1.2), c1[1] + r * Math.sin(i / 6 * 6.283 - 1.2)]);
    S.push({ k: "circle", c: c1, r: 34, t: th + .3, dur: .5, w: 5 });
    cities.forEach((p, i) => {
      S.push({ k: "line", p: [c1[0], c1[1], p[0], p[1]], t: th + .6 + i * .1, dur: .3 });
      S.push({ k: "dot", c: p, r: 12, t: th + .85 + i * .1 });
    });
    const tt = T(D, "transit", th + 1.8);   // one trip: city -> hub -> city
    S.push({ k: "path", path: `M${cities[1][0]} ${cities[1][1]} L${c1[0]} ${c1[1]} L${cities[4][0]} ${cities[4][1]}`, t: tt, dur: .7, red: true, w: 6 });
    S.push({ k: "text", x: c1[0], y: c1[1] + r + 70, s: "ترانزيت.. وانتظار", size: 32, bold: false, font: "AmiriR", dim: true, t: tt + .3 });
    const ts = T(D, "storm", -1);
    if (ts >= 0) S.push({ k: "circle", c: c1, r: 70, t: ts, dur: .5, red: true, w: 6 },
                        { k: "text", x: c1[0], y: c1[1] + r + 125, s: "عاصفة في المحور = كله يقف", size: 32, red: true, t: ts + .3 });
    const tp = T(D, "p2p", tt + 1.2);
    S.push(...panel(...c2, r, "من نقطة لنقطة", "Point-to-Point", tp));
    const tri = [[c2[0], c2[1] - r * .85], [c2[0] + r * .95, c2[1] + r * .6], [c2[0] - r * .95, c2[1] + r * .6]];
    const names = D.cities || ["دالاس", "هيوستن", "سان أنطونيو"];
    tri.forEach((p, i) => { const q = tri[(i + 1) % 3]; S.push({ k: "line", p: [...p, ...q], t: tp + .3 + i * .3, dur: .35, red: true, w: 6 }); });
    tri.forEach((p, i) => {
      S.push({ k: "dot", c: p, r: 14, t: tp + .3 + i * .2 });
      S.push({ k: "text", x: p[0], y: p[1] + (i === 0 ? -32 : 58), s: names[i], size: V ? 36 : 34, t: tp + .45 + i * .2 });
    });
    S.push({ k: "text", x: c2[0], y: c2[1] + r + 70, s: "طيران مباشر.. من غير ترانزيت", size: 32, bold: false, font: "AmiriR", dim: true, t: tp + 1.3 });
    if (!V) S.push({ k: "line", p: [W / 2, 160, W / 2, H - 90], t: tp - .2, dur: .5, w: 2 });
    return S.concat(credit(W, H, D, th + .5));
  },

  // the Flywheel: each link appears as it is said (beats step0..), «هتقف» jams it
  flywheel(W, H, V, D) {
    const S = [];
    const steps = D.steps || ["نوع واحد من الطيارات", "صيانة أسرع وأرخص", "الطيارة تطير أكتر", "تكلفة الكرسي تقل", "سعر أقل", "زباين أكتر"];
    const cx = W / 2, cy = V ? 790 : 515, R = V ? 195 : 250;
    S.push({ k: "text", x: cx, y: V ? 250 : 70, s: D.title || "العجلة", size: V ? 64 : 48, t: .1 });
    S.push({ k: "text", x: cx, y: V ? 305 : 112, s: "The Flywheel", size: 26, font: "Typewriter", bold: false, dim: true, t: .25 });
    const n = steps.length, pts = steps.map((_, i) => {
      const a = -Math.PI / 2 + i / n * 2 * Math.PI;
      return [cx + R * Math.cos(a), cy + R * Math.sin(a), a];
    });
    let last = .5;
    pts.forEach(([x, y, a], i) => {
      const t = Math.max(T(D, `step${i}`, .5 + i * .9), last); last = t + .2;
      const lx = V ? cx + (R + 120) * Math.cos(a) : x + Math.cos(a) * 44, ly = V ? cy + (R + 75) * Math.sin(a) + 14 : y + Math.sin(a) * 52 + 12;
      const anchor = V || Math.abs(Math.cos(a)) < .3 ? "middle" : (Math.cos(a) > 0 ? "start" : "end");
      S.push({ k: "dot", c: [x, y], r: 13, t });
      S.push({ k: "text", x: lx, y: ly, s: steps[i], size: V ? 36 : 32, anchor, t: t + .05 });
      const [, , a2r] = pts[(i + 1) % n], a2 = a2r < a ? a2r + 2 * Math.PI : a2r;
      const am = (a + a2) / 2, rr = R * .78;
      const sx = cx + rr * Math.cos(a + .2), sy = cy + rr * Math.sin(a + .2);
      const ex = cx + rr * Math.cos(a2 - .2), ey = cy + rr * Math.sin(a2 - .2);
      const mx = cx + rr * 1.06 * Math.cos(am), my = cy + rr * 1.06 * Math.sin(am);
      const ah = Math.atan2(ey - my, ex - mx), h = 18;
      S.push({ k: "path", path: `M${sx} ${sy} Q${mx} ${my} ${ex} ${ey} M${ex - h * Math.cos(ah - .5)} ${ey - h * Math.sin(ah - .5)} L${ex} ${ey} L${ex - h * Math.cos(ah + .5)} ${ey - h * Math.sin(ah + .5)}`,
               t: t + .25, dur: .35, red: true, w: 5 });
    });
    S.push({ k: "circle", c: [cx, cy], r: 66, t: last + .2, dur: .5, red: true, w: 5 });
    S.push({ k: "text", x: cx, y: cy + 14, s: D.center || "بتلف أسرع", size: 32, red: true, t: last + .4 });
    const tj = T(D, "jam", -1);
    if (tj >= 0) S.push({ k: "line", p: [cx - R * .55, cy - R * .55, cx + R * .55, cy + R * .55], t: tj, dur: .3, red: true, w: 9 },
                        { k: "text", x: V ? cx : W * .86, y: V ? cy + R + 250 : cy + 10, s: D.jam || "لو بطّلت واحدة.. العجلة تقف", size: V ? 46 : 34, red: true, t: tj + .2 });
    return S.concat(credit(W, H, D, .5));
  },

  // Straddling: trying to stand in two places at once (beats: full, low, lite, ted, fail)
  straddling(W, H, V, D) {
    const S = [];
    S.push(...heading(W, V, D, "الوقوف على حبلين", "Straddling", .1, V ? 170 : 95));
    const L = V ? [W / 2, 450] : [W * .22, 420], R = V ? [W / 2, 1060] : [W * .78, 420], M = V ? [W / 2, 755] : [W / 2, 610];
    const cr = V ? 150 : 130, big = V ? 54 : 42, sm = V ? 28 : 22;
    const tf = T(D, "full", .5), tl = T(D, "low", tf + .5);
    S.push({ k: "circle", c: L, r: cr, t: tf, dur: .5 });
    S.push({ k: "text", x: L[0], y: L[1] - 6, s: "خدمة كاملة", size: big, t: tf + .3 });
    S.push({ k: "text", x: L[0], y: L[1] + 46, s: "Full Service", size: sm, font: "Typewriter", bold: false, dim: true, t: tf + .4 });
    S.push({ k: "circle", c: R, r: cr, t: tl, dur: .5 });
    S.push({ k: "text", x: R[0], y: R[1] - 6, s: "سعر رخيص", size: big, t: tl + .3 });
    S.push({ k: "text", x: R[0], y: R[1] + 46, s: "Low Cost", size: sm, font: "Typewriter", bold: false, dim: true, t: tl + .4 });
    const t1 = T(D, "lite", tl + .9), t2 = T(D, "ted", t1 + .6);
    if (V) {   // pulled up and down at once
      S.push({ k: "arrow", p: [M[0] - 150, M[1] - 75, M[0] - 150, L[1] + cr + 12], t: t1, dur: .4 });
      S.push({ k: "arrow", p: [M[0] + 150, M[1] + 60, M[0] + 150, R[1] - cr - 12], t: t1 + .2, dur: .4 });
    } else {
      S.push({ k: "arrow", p: [M[0] - 40, M[1] - 60, L[0] + 80, L[1] + 110], t: t1, dur: .4 });
      S.push({ k: "arrow", p: [M[0] + 40, M[1] - 60, R[0] - 80, R[1] + 110], t: t1 + .2, dur: .4 });
    }
    S.push({ k: "text", id: "lite", x: M[0], y: M[1] + (V ? -12 : 10), s: "Continental Lite", size: V ? 42 : 34, font: "Typewriter", bold: false, t: t1 });
    S.push({ k: "text", id: "ted", x: M[0], y: M[1] + (V ? 48 : 60), s: "Ted (United)", size: V ? 40 : 32, font: "Typewriter", bold: false, t: t2 });
    const tx = T(D, "fail", t2 + .8);
    S.push({ k: "strike", of: "lite", t: tx, dur: .3 }, { k: "strike", of: "ted", t: tx + .2, dur: .3 });
    S.push({ k: "text", x: W / 2, y: V ? 1340 : 800, s: D.result || "فشل", size: V ? 84 : 58, red: true, t: tx + .3 });
    return S.concat(credit(W, H, D, .5));
  },
  // Mintzberg: the planned road vs the road that really happened (beats: deliberate, emergent, pattern, learner)
  two_roads(W, H, V, D) {
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    const S = [];
    S.push(...heading(W, V, D, "طريقين للاستراتيجية", "Deliberate vs Emergent", .1, V ? 190 : 95));
    const a = V ? [W / 2, 1500] : [W * .86, 640], b = V ? [W / 2, 430] : [W * .14, 640];   // start (now) -> goal
    const td = T(D, "deliberate", .5);
    S.push({ k: "dot", c: a, r: 16, t: td });
    S.push({ k: "text", x: a[0] + (V ? 0 : 30), y: a[1] + (V ? 70 : -36), s: "النهارده", size: V ? 40 : 34, t: td });
    S.push({ k: "arrow", p: [...a, ...b], t: td + .2, dur: .9, w: 5 });
    S.push({ k: "text", x: V ? W / 2 + 190 : W / 2, y: V ? 960 : 560, s: "المخططة", size: V ? 50 : 46, t: td + .6 });
    S.push({ k: "text", x: V ? W / 2 + 190 : W / 2, y: V ? 1006 : 600, s: "Deliberate", size: 26, font: "Typewriter", bold: false, dim: true, t: td + .7 });
    const te = Math.max(T(D, "emergent", td + 2), td + 1.2);
    const wig = V
      ? `M${a[0]} ${a[1]} C${a[0] - 260} 1350 ${a[0] - 60} 1180 ${a[0] - 250} 1030 S ${a[0] - 120} 760 ${a[0] - 300} 640 S ${b[0] - 200} 500 ${b[0] - 230} 420`
      : `M${a[0]} ${a[1]} C${W * .78} 880 ${W * .66} 760 ${W * .6} 850 S ${W * .44} 980 ${W * .38} 860 S ${W * .24} 740 ${W * .2} 860`;
    S.push({ k: "path", path: wig, t: te, dur: 1.6, red: true, w: 6 });
    const ex = V ? [b[0] - 230, 420] : [W * .2, 860];
    S.push({ k: "dot", c: ex, r: 16, red: true, t: te + 1.6 });
    S.push({ k: "text", x: V ? W / 2 + 190 : W * .5, y: V ? 1380 : 1005, s: "الناشئة", size: V ? 50 : 46, red: true, t: te + .5 });
    S.push({ k: "text", x: V ? W / 2 + 190 : W * .5, y: V ? 1426 : 1042, s: "Emergent", size: 26, font: "Typewriter", bold: false, dim: true, t: te + .6 });
    const tp = T(D, "pattern", -1);
    if (tp >= 0) S.push({ k: "text", x: V ? ex[0] + 40 : ex[0], y: V ? ex[1] - 60 : ex[1] + 70, s: "اللي حصل فعلاً", size: V ? 40 : 34, red: true, t: tp });
    const tl = T(D, "learner", -1);
    if (tl >= 0) S.push({ k: "text", x: W / 2, y: V ? 1700 : 330, s: D.learner || "المدير هنا.. متعلّم مش قائد أوركسترا", size: V ? 40 : 36, bold: false, font: "AmiriR", t: tl });
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, td + .5));
  },

  // the by-product: the game is struck, the tool they built for themselves is circled (beats: game, tool, notgame, real, byproduct)
  byproduct(W, H, V, D) {
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    const S = [];
    const g = V ? [W / 2, 560] : [W * .7, 470], k = V ? [W / 2, 1230] : [W * .3, 470];
    const tg = T(D, "game", .4);
    S.push({ k: "circle", c: g, r: V ? 210 : 190, t: tg, dur: .6 });
    S.push({ k: "text", id: "game", x: g[0], y: g[1] - 10, s: D.game || "اللعبة", size: V ? 76 : 70, t: tg + .3 });
    S.push({ k: "text", x: g[0], y: g[1] + 50, s: "Glitch", size: 30, font: "Typewriter", bold: false, dim: true, t: tg + .4 });
    if (D.cost) { needCredit(D, "byproduct cost"); S.push({ k: "text", x: g[0], y: g[1] + (V ? 270 : 250), s: D.cost, size: V ? 40 : 34, bold: false, font: "AmiriR", dim: true, t: tg + .8 }); }
    const tt = Math.max(T(D, "tool", tg + 1.5), tg + .8);
    S.push(V ? { k: "arrow", p: [g[0], g[1] + 330, k[0], k[1] - 230], t: tt, dur: .5 }
             : { k: "arrow", p: [g[0] - 220, g[1], k[0] + 210, k[1]], t: tt, dur: .5 });
    S.push({ k: "text", x: k[0], y: k[1] - 10, s: D.tool || "أداة الشات", size: V ? 66 : 60, t: tt + .3 });
    S.push({ k: "text", x: k[0], y: k[1] + 46, s: D.tool_note || "اللي بنوها لنفسهم", size: V ? 36 : 30, bold: false, font: "AmiriR", dim: true, t: tt + .5 });
    const tn = Math.max(T(D, "notgame", tt + 1), tt + .4);
    S.push({ k: "strike", of: "game", t: tn, dur: .3 });
    const tr = Math.max(T(D, "real", tn + .8), tn + .3);
    S.push({ k: "circle", c: k, r: V ? 200 : 180, t: tr, dur: .6, red: true, w: 6 });
    const tb = T(D, "byproduct", tr + 1.5);
    S.push({ k: "text", x: W / 2, y: V ? 1620 : 830, s: "المنتج الثانوي", size: V ? 64 : 58, red: true, t: tb });
    S.push({ k: "text", x: W / 2, y: V ? 1672 : 878, s: "By-product", size: 28, font: "Typewriter", bold: false, dim: true, t: tb + .1 });
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, tg + .5));
  },

  // the nervous system: scattered apps wired into one place (beats: center, apps, many, one)
  nerve_hub(W, H, V, D) {
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    const S = [], c = V ? [W / 2, 900] : [W / 2, 540], R = V ? 380 : 330;
    const apps = D.apps || ["Google Drive", "Gmail"], n = 10;
    const tc = T(D, "center", .3);
    S.push({ k: "text", x: W / 2, y: V ? 230 : 95, s: D.title || "المركز العصبي", size: V ? 60 : 50, t: tc });
    S.push({ k: "text", x: W / 2, y: V ? 280 : 138, s: "One place for work", size: 26, font: "Typewriter", bold: false, dim: true, t: tc + .1 });
    S.push({ k: "circle", c, r: V ? 110 : 95, t: tc + .2, dur: .6, w: 5 });
    S.push({ k: "text", x: c[0], y: c[1] + 16, s: D.center || "Slack", size: V ? 50 : 44, font: "Typewriter", t: tc + .5 });
    const pts = [...Array(n)].map((_, i) => { const a = -Math.PI / 2 + i / n * 2 * Math.PI; return [c[0] + R * Math.cos(a), c[1] + R * Math.sin(a) * (V ? 1 : .82), a]; });
    const ta = Math.max(T(D, "apps", tc + 1.5), tc + .8), tm = Math.max(T(D, "many", ta + 1.5), ta + .6);
    pts.forEach(([x, y, a], i) => {
      const named = i < apps.length, t = named ? ta + i * .3 : tm + (i - apps.length) * .08;
      S.push({ k: "dot", c: [x, y], r: 12, t });
      if (named) S.push({ k: "text", x: x + (V ? 0 : Math.cos(a) * 30), y: y + (V ? -30 : Math.sin(a) * 40 - 8), s: apps[i], size: V ? 30 : 26, font: "Typewriter", bold: false,
                         anchor: V || Math.abs(Math.cos(a)) < .3 ? "middle" : (Math.cos(a) > 0 ? "start" : "end"), t: t + .1 });
    });
    S.push({ k: "text", x: W / 2, y: V ? 1450 : H - 175, s: D.many || "برامج كتير كل يوم..", size: V ? 44 : 36, bold: false, font: "AmiriR", dim: true, t: tm + .4 });
    const to = Math.max(T(D, "one", tm + 1.5), tm + .9);
    pts.forEach(([x, y], i) => {
      const f = (V ? 110 : 95) / Math.hypot(x - c[0], y - c[1]);
      S.push({ k: "line", p: [x, y, c[0] + (x - c[0]) * f, c[1] + (y - c[1]) * f], t: to + i * .05, dur: .25, red: true, w: 4 });
    });
    S.push({ k: "text", x: W / 2, y: V ? 1540 : H - 70, s: D.one || "..بقوا في مكان واحد", size: V ? 48 : 40, red: true, t: to + .6 });
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, tc + .5));
  },

  // bottom-up adoption: free for employees, it spreads, management ends up paying (beats: it, free, share, paid, bottom_up)
  bottom_up(W, H, V, D) {
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    const S = [];
    const yTop = V ? 520 : 250, yMid = V ? 930 : 520, yBot = V ? 1340 : 790, x = W / 2;
    const ti = T(D, "it", .3);
    S.push({ k: "text", id: "it", x, y: yTop, s: D.top_no || "يبيع للإدارات", size: V ? 54 : 50, t: ti });
    S.push({ k: "strike", of: "it", t: ti + .9, dur: .3 });
    const tf = Math.max(T(D, "free", ti + 1.5), ti + 1.2);
    const people = V ? 5 : 7, span = V ? 760 : 1100;
    for (let i = 0; i < people; i++) S.push({ k: "dot", c: [x - span / 2 + i * span / (people - 1), yBot], r: 15, t: tf + i * .08 });
    S.push({ k: "text", x, y: yBot + 80, s: D.free || "نسخة ببلاش للموظفين", size: V ? 46 : 42, t: tf + .3 });
    const ts = Math.max(T(D, "share", tf + 2), tf + .8);
    for (let i = 0; i < people - 1; i++) {
      const x0 = x - span / 2 + i * span / (people - 1), x1 = x0 + span / (people - 1);
      S.push({ k: "path", path: `M${x0 + 18} ${yBot - 10} Q${(x0 + x1) / 2} ${yBot - 70} ${x1 - 18} ${yBot - 10}`, t: ts + i * .12, dur: .3, w: 3 });
    }
    S.push({ k: "text", x, y: yMid + 10, s: D.share || "الفرق بتشاركها مع بعض", size: V ? 42 : 38, bold: false, font: "AmiriR", t: ts + .5 });
    const tp = Math.max(T(D, "paid", ts + 2), ts + .8);
    S.push({ k: "text", x, y: yTop + (V ? 110 : 90), s: D.paid || "الإدارة تشتري المدفوعة", size: V ? 50 : 46, red: true, t: tp });
    const tb = Math.max(T(D, "bottom_up", tp + 1.5), tp + .6);
    const ax = V ? W - 110 : W * .14;
    S.push({ k: "arrow", p: [ax, yBot, ax, yTop + 20], t: tb, dur: .6, red: true, w: 7 });
    S.push({ k: "text", x: V ? W / 2 : ax, y: V ? 1560 : yBot + 160, s: "من تحت لفوق", size: V ? 54 : 44, red: true, t: tb + .3 });
    S.push({ k: "text", x: V ? W / 2 : ax, y: V ? 1610 : yBot + 200, s: "Bottom-Up Adoption", size: 26, font: "Typewriter", bold: false, dim: true, t: tb + .4 });
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, ti + .5));
  },

  // Greyball: an officer asks for a ride, the app checks who it is, fences him off and shows him ghost cars
  // (beats: officer, card, fence, ghost, busy); our drawing of the reported mechanism, the reporting is credited
  greyball(W, H, V, D) {
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    needCredit(D, "greyball");
    const S = [];
    const off = V ? [W / 2, 430] : [1530, 420], mid = V ? [W / 2, 990] : [W / 2, 470], ph = V ? [W / 2, 1400] : [390, 480];
    const to = T(D, "officer", .3);
    S.push(...heading(W, V, D, "جراي بول", "Greyball", to, V ? 150 : 95));
    S.push({ k: "circle", c: off, r: V ? 70 : 62, t: to, dur: .5, w: 5 });
    S.push({ k: "text", x: off[0], y: off[1] + 14, s: D.badge || "مرور", size: V ? 40 : 34, t: to + .3 });
    S.push({ k: "text", x: off[0], y: off[1] + (V ? 125 : 115), s: D.officer || "ضابط بيطلب أوبر", size: V ? 46 : 40, t: to + .4, id: "offl" });
    const tc = Math.max(T(D, "card", to + 1.6), to + .8);
    const fr = V ? 205 : 190;   // the fence (drawn later) goes round the officer and his label
    S.push(V ? { k: "arrow", p: [off[0], off[1] + 45 + fr + 15, mid[0], mid[1] - 120], t: tc - .3, dur: .4 }
             : { k: "arrow", p: [off[0] - fr - 15, off[1] + 45, mid[0] + 290, mid[1]], t: tc - .3, dur: .4 });
    const bw = V ? 380 : 270, bh = 105;
    S.push({ k: "path", path: `M${mid[0] - bw} ${mid[1] - bh} L${mid[0] + bw} ${mid[1] - bh} L${mid[0] + bw} ${mid[1] + bh} L${mid[0] - bw} ${mid[1] + bh} Z`, t: tc, dur: .6, w: 4 });
    S.push({ k: "text", x: mid[0], y: mid[1] - 30, s: D.check || "أوبر بتحلل بياناته", size: V ? 42 : 36, t: tc + .3 });
    S.push({ k: "text", x: mid[0], y: mid[1] + 40, s: D.card || "كارته مربوط بالشرطة؟", size: V ? 38 : 32, bold: false, font: "AmiriR", t: tc + .5 });
    const tf = Math.max(T(D, "fence", tc + 1.5), tc + .8);
    S.push({ k: "circle", c: [off[0], off[1] + 45], r: fr, t: tf, dur: .7, red: true, w: 5 });
    const gx = V ? off[0] + fr + 15 : off[0], gy = V ? off[1] + 60 : off[1] + 45 + fr + 50;
    S.push({ k: "text", x: gx, y: gy, s: "حظر جغرافي", size: V ? 40 : 36, red: true, anchor: V ? "start" : "middle", t: tf + .4 });
    S.push({ k: "text", x: gx, y: gy + 36, s: "Geofencing", size: 24, font: "Typewriter", bold: false, dim: true, anchor: V ? "start" : "middle", t: tf + .5 });
    const tg = Math.max(T(D, "ghost", tf + 1.5), tf + .8);
    S.push(V ? { k: "arrow", p: [mid[0], mid[1] + bh + 20, ph[0], ph[1] - 215], t: tg - .3, dur: .4 }
             : { k: "arrow", p: [mid[0] - bw - 25, mid[1], ph[0] + 160, ph[1]], t: tg - .3, dur: .4 });
    const pw = V ? 130 : 125, phh = V ? 185 : 210;
    S.push({ k: "path", path: `M${ph[0] - pw} ${ph[1] - phh} L${ph[0] + pw} ${ph[1] - phh} L${ph[0] + pw} ${ph[1] + phh} L${ph[0] - pw} ${ph[1] + phh} Z`, t: tg, dur: .6, w: 5 });
    S.push({ k: "line", p: [ph[0] - 35, ph[1] - phh + 28, ph[0] + 35, ph[1] - phh + 28], t: tg + .3, dur: .15, w: 4 });
    S.push({ k: "circle", c: [ph[0], ph[1] + phh - 32], r: 14, t: tg + .3, dur: .2, w: 3 });
    const cars = [[-.5, -.55], [.4, -.35], [-.2, -.05], [.45, .2], [-.45, .4]];
    cars.forEach(([fx, fy], i) => {
      const x = ph[0] + fx * pw, y = ph[1] + fy * phh;
      S.push({ k: "path", path: `M${x - 22} ${y - 11} L${x + 22} ${y - 11} L${x + 22} ${y + 11} L${x - 22} ${y + 11} Z`, t: tg + .4 + i * .15, dur: .2, w: 2 });
    });
    S.push({ k: "text", x: ph[0], y: ph[1] + phh + (V ? 60 : 55), s: D.ghost || "عربيات وهمية", size: V ? 42 : 38, t: tg + 1.1 });
    S.push({ k: "text", x: ph[0], y: ph[1] + phh + (V ? 100 : 92), s: "Ghost cars", size: 24, font: "Typewriter", bold: false, dim: true, t: tg + 1.2 });
    const tb = Math.max(T(D, "busy", tg + 2), tg + 1.4);
    S.push({ k: "text", x: V ? W / 2 : mid[0], y: V ? 1770 : 900, s: D.busy || "كل العربيات مشغولة.. ومافيش حد جاي", size: V ? 46 : 46, red: true, t: tb });
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, to + .5));
  },

  // two products side by side: the one that failed (right, read first) vs the one that won (left)
  // beats: game, public, many (right column), pain, b2b, rare (left column); labels can be overridden in D.right / D.left
  versus(W, H, V, D) {
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    const S = [], R = D.right || {}, L = D.left || {};
    const cr = V ? [W / 2, 330] : [W * .74, 230], cl = V ? [W / 2, 1110] : [W * .26, 230];   // column heads
    const gap = V ? 135 : 150, big = V ? 64 : 66, row = V ? 48 : 50, en = 26;
    const col = (c, head, head_en, rows, keys, red, t0) => {
      const out = [];
      out.push({ k: "text", id: red ? "lhead" : "rhead", x: c[0], y: c[1], s: head, size: big, red, t: t0 });
      out.push({ k: "text", x: c[0], y: c[1] + 44, s: head_en, size: 30, font: "Typewriter", bold: false, dim: true, t: t0 + .1 });
      let last = t0;
      rows.forEach(([ar, eng], i) => {
        const t = Math.max(T(D, keys[i], last + 1.2), last + .4); last = t;
        const y = c[1] + 60 + gap * (i + 1);
        out.push({ k: "text", x: c[0], y, s: ar, size: row, red: red && i === rows.length - 1, bold: !red || i === 0, t });
        if (eng) out.push({ k: "text", x: c[0], y: y + 40, s: eng, size: en, font: "Typewriter", bold: false, dim: true, t: t + .1 });
      });
      return [out, last];
    };
    const tg = T(D, "game", .4);
    const [rs, rl] = col(cr, R.head || "جليتش", R.head_en || "Glitch",
      [[R.game || "لعبة.. ترفيه", (R.en || [])[0] ?? "Entertainment"], [R.public || "للجمهور العام", (R.en || [])[1] ?? "B2C"], [R.many || "منافسين كتير", (R.en || [])[2] ?? null]],
      ["game", "public", "many"], false, tg);
    S.push(...rs);
    if (V) S.push({ k: "line", p: [140, 930, W - 140, 930], t: tg + .3, dur: .6, w: 3 });
    else S.push({ k: "line", p: [W / 2, 170, W / 2, 880], t: tg + .3, dur: .6, w: 3 });
    const tp = Math.max(T(D, "pain", rl + 1.5), rl + .6);
    if (D.strike !== false) S.push({ k: "strike", of: "rhead", t: tp, dur: .35 });   // strike: false for two sides that are not winner and loser
    const [ls, ll] = col(cl, L.head || "سلاك", L.head_en || "Slack",
      [[L.pain || "بتحل ألم حقيقي", (L.en || [])[0] ?? "Pain point"], [L.b2b || "أداة شغل للشركات", (L.en || [])[1] ?? "B2B"], [L.rare || "مفيش زيها كتير", (L.en || [])[2] ?? null]],
      ["pain", "b2b", "rare"], true, tp + .3);
    S.push(...ls);
    const lastY = cl[1] + 60 + gap * 3;
    S.push({ k: "line", p: [cl[0] - (V ? 220 : 230), lastY + 30, cl[0] + (V ? 220 : 230), lastY + 30], t: ll + .4, dur: .45, red: true, w: 5 });
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, tg + .5));
  },

  // a list of questions written one by one (beats q0..qn), optional closing line (beat close)
  questions(W, H, V, D) {
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    const S = [];
    S.push(...heading(W, V, D, D.title || "المجلس", D.title_en || "The Council", .1, V ? 220 : 110));
    const qs = D.rows || [], top = V ? 520 : 300, gap = V ? 210 : 140;
    let last = .5;
    qs.forEach((q, i) => {
      const t = Math.max(T(D, `q${i}`, .6 + i * 1.4), last); last = t + .3;
      S.push({ k: "text", x: V ? W - 70 : W * .78, y: top + i * gap, s: "؟", size: V ? 70 : 62, red: true, anchor: "start", t });
      S.push({ k: "text", x: V ? W - 120 : W * .76, y: top + i * gap, s: q, size: V ? 40 : 46, anchor: "end", t: t + .05 });
    });
    const tc = T(D, "close", -1);
    if (tc >= 0 && D.close) {
      S.push({ k: "line", p: [W * .2, top + qs.length * gap - (V ? 40 : 50), W * .8, top + qs.length * gap - (V ? 40 : 50)], t: tc, dur: .4, red: true, w: 3 });
      S.push({ k: "text", x: W / 2, y: top + qs.length * gap + (V ? 50 : 30), s: D.close, size: V ? 44 : 40, red: true, t: tc + .2 });
    }
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, .5));
  },
  // a few questions, each answered for the case in hand (beats q0,a0,q1,a1,...; optional closing line, beat close)
  answers(W, H, V, D) {
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    const S = [];
    S.push(...heading(W, V, D, D.title || "", D.title_en || "", .1, V ? 200 : 100));
    const rows = D.rows || [], top = V ? 470 : 270, gap = V ? 330 : 205;
    let last = .5;
    rows.forEach((r, i) => {
      const y = top + i * gap;
      const tq = Math.max(T(D, `q${i}`, .6 + i * 2), last); last = tq + .3;
      S.push({ k: "text", x: V ? W - 70 : W * .82, y, s: "؟", size: V ? 70 : 62, red: true, anchor: "start", t: tq });
      S.push({ k: "text", x: V ? W - 120 : W * .80, y, s: r.q, size: V ? 44 : 50, anchor: "end", t: tq + .05 });
      const ta = Math.max(T(D, `a${i}`, tq + 1.5), last); last = ta + .3;
      S.push({ k: "line", p: V ? [W - 150, y + 40, 150, y + 40] : [W * .80, y + 42, W * .22, y + 42], t: ta, dur: .45, w: 2, dim: true });
      S.push({ k: "text", x: V ? W - 150 : W * .76, y: y + (V ? 110 : 102), s: r.a, size: V ? 42 : 46, red: true, anchor: "end", t: ta + .2 });
    });
    const tc = T(D, "close", -1);
    if (tc >= 0 && D.close) {
      const yc = top + rows.length * gap + (V ? 40 : 20);
      S.push({ k: "text", x: W / 2, y: yc, s: D.close, size: V ? 50 : 54, red: true, t: tc });
      S.push({ k: "line", p: [W * .3, yc + 30, W * .7, yc + 30], t: tc + .4, dur: .45, red: true, w: 5 });
    }
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, .5));
  },
  // the environmental school: outside forces press on the company, it reacts, they decide (beats: react, f0..f2, decide)
  environment(W, H, V, D) {
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    const S = [], c = V ? [W / 2, 1230] : [W / 2, 640], r = V ? 165 : 150;
    S.push(...heading(W, V, D, "المدرسة البيئية", D.title_en || "The Environmental School", .1, V ? 200 : 100));
    S.push({ k: "circle", c, r, t: .4, dur: .6, w: 5 });
    S.push({ k: "text", x: c[0], y: c[1] + 16, s: D.center || "الشركة", size: 60, t: .7 });
    const tr = T(D, "react", 1.6);
    S.push({ k: "text", x: c[0], y: c[1] + r + 95, s: D.react || "بتعمل رد فعل", size: 50, red: true, t: tr });
    const F = D.forces || ["الاقتصاد", "التكنولوجيا", "القوانين"];
    const at = V ? [[W * .80, 480], [W * .5, 700], [W * .20, 480]] : [[W * .84, 400], [W * .84, 860], [W * .16, 400]];
    let last = tr;
    F.forEach((f, i) => {
      const [x, y] = at[i], t = Math.max(T(D, `f${i}`, last + 1), last + .3); last = t;
      S.push({ k: "text", x, y, s: f, size: 56, t });
      const px = V ? x : x + (x > c[0] ? -190 : 190), py = V ? y + 45 : y - 10;
      const a = Math.atan2(c[1] - py, c[0] - px);
      S.push({ k: "arrow", p: [px, py, c[0] - Math.cos(a) * (r + 25), c[1] - Math.sin(a) * (r + 25)], t: t + .25, dur: .45, w: 5 });
    });
    const td = Math.max(T(D, "decide", last + 1.5), last + .8);
    S.push({ k: "text", x: V ? W / 2 : W * .16, y: V ? 1640 : 850, s: D.decide || "مين يعيش.. ومين يموت", size: V ? 60 : 50, red: true, t: td });
    S.push({ k: "line", p: V ? [W * .25, 1680, W * .75, 1680] : [W * .05, 890, W * .27, 890], t: td + .4, dur: .4, red: true, w: 5 });
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, .8));
  },

  // the same thing on two sides: rows of {mid, r, l}, each side's line lands on its own words
  // (beats: m0, r0, l0, m1, ...; same: the closing line D.close). hold_rows: rows already on the board at the start
  parallel(W, H, V, D) {
    if (V && D.right_art && D.left_art && (D.rows || []).length === 1) return pairTall(W, H, D);
    const W0 = W, H0 = H; W = V ? 1080 : 1920; H = V ? 1920 : 1080;
    const S = [], rows = D.rows || [], held = D.hold_rows || 0;
    const xr = V ? W * .76 : W * .77, xl = V ? W * .24 : W * .23, y0 = V ? 340 : 190, big = V ? 60 : 70;
    S.push({ k: "text", id: "rh", x: xr, y: y0, s: D.right, size: big, t: .2 });
    S.push({ k: "text", x: xl, y: y0, s: D.left, size: big, red: true, t: .4 });
    if (D.right_en) S.push({ k: "text", x: xr, y: y0 + 58, s: D.right_en, size: 28, font: "Typewriter", bold: false, dim: true, t: .35 });
    if (D.left_en) S.push({ k: "text", x: xl, y: y0 + 58, s: D.left_en, size: 28, font: "Typewriter", bold: false, dim: true, t: .55 });
    const top = y0 + (V ? 330 : 230), gap = V ? 360 : D.gap || 255;
    let last = .6;
    rows.forEach((w, i) => {
      const y = top + i * gap, h = i < held;
      const said = (k, d) => T(D, k + i, d);   // a spoken beat is taken as is: a side may be named out of order
      const tm = h ? .5 : said("m", last + .6); if (!h) last = Math.max(last, tm + .2);
      S.push({ k: "text", x: W / 2, y, s: w.mid, size: V ? 56 : 54, red: true, t: tm });
      if (w.en) S.push({ k: "text", x: W / 2, y: y + 40, s: w.en, size: 26, font: "Typewriter", bold: false, dim: true, t: tm + .1 });
      const tr = h ? .6 : said("r", last + .8), tl = h ? .7 : said("l", tr + 1); if (!h) last = Math.max(tr, tl);
      const yy = V ? y + 130 : y, s = V ? 42 : 46;
      if (!V) S.push({ k: "arrow", p: [W / 2 + 190, y - 14, xr - 235, y - 14], t: tr, dur: .3, w: 4 }, { k: "arrow", p: [W / 2 - 190, y - 14, xl + 235, y - 14], t: tl, dur: .3, w: 4 });
      S.push({ k: "text", x: xr, y: yy, s: w.r, size: s, t: tr + .15 }, { k: "text", x: xl, y: yy, s: w.l, size: s, t: tl + .15 });
    });
    if (D.close) {
      const tc = T(D, "close", last + 1.2), yc = V ? 1650 : 960;
      S.push({ k: "text", x: W / 2, y: yc, s: D.close, size: V ? 54 : 56, red: true, t: tc });
      S.push({ k: "line", p: [W * .32, yc + 32, W * .68, yc + 32], t: tc + .4, dur: .4, red: true, w: 5 });
    }
    return fit(S, W0 / W, H0 / H).concat(credit(W0, H0, D, .8));
  },
};
