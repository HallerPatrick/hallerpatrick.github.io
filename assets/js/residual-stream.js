/* Interactive figures for the residual stream post. Vanilla JS, no dependencies. */
(function () {
  "use strict";

  var NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, parent) {
    var node = document.createElementNS(NS, tag);
    for (var k in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, k)) node.setAttribute(k, attrs[k]);
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent, x, y, str, cls, anchor) {
    var t = el("text", { x: x, y: y, "class": cls || "t", "text-anchor": anchor || "start" }, parent);
    t.textContent = str;
    return t;
  }

  function svg(parent, w, h, label) {
    var s = el("svg", { viewBox: "0 0 " + w + " " + h, role: "img", "aria-label": label });
    parent.appendChild(s);
    return s;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function h(tag, cls, parent, html) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (html !== undefined) node.innerHTML = html;
    if (parent) parent.appendChild(node);
    return node;
  }

  function button(parent, label, onClick) {
    var b = h("button", "rs-btn", parent);
    b.type = "button";
    b.textContent = label;
    b.addEventListener("click", onClick);
    return b;
  }

  function slider(parent, label, min, max, step, value, onInput) {
    var lab = h("label", "", parent);
    var span = h("span", "", lab);
    var input = document.createElement("input");
    input.type = "range";
    input.min = min;
    input.max = max;
    input.step = step;
    input.value = value;
    lab.appendChild(input);
    var out = h("span", "rs-stat", lab);
    function update() {
      span.textContent = label;
      out.textContent = onInput(parseFloat(input.value));
    }
    input.addEventListener("input", update);
    update();
    return input;
  }

  function mulberry32(seed) {
    return function () {
      seed |= 0;
      seed = (seed + 0x6d2b79f5) | 0;
      var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussian(rand) {
    var u = 1 - rand();
    var v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function arrow(parent, x1, y1, x2, y2, cls) {
    el("line", { x1: x1, y1: y1, x2: x2, y2: y2, "class": cls || "s" }, parent);
    var a = Math.atan2(y2 - y1, x2 - x1);
    var s = 6;
    el("path", {
      d: "M" + x2 + "," + y2 +
        " L" + (x2 - s * Math.cos(a - 0.45)) + "," + (y2 - s * Math.sin(a - 0.45)) +
        " L" + (x2 - s * Math.cos(a + 0.45)) + "," + (y2 - s * Math.sin(a + 0.45)) + " Z",
      "class": (cls === "sm" || cls === "sm dash") ? "fm" : (cls === "sa" ? "fa" : "fm")
    }, parent);
  }

  function plus(parent, x, y, r, off) {
    el("circle", { cx: x, cy: y, r: r, "class": off ? "box-off" : "box" }, parent);
    if (!off) {
      el("line", { x1: x - r + 3, y1: y, x2: x + r - 3, y2: y, "class": "s" }, parent);
      el("line", { x1: x, y1: y - r + 3, x2: x, y2: y + r - 3, "class": "s" }, parent);
    }
  }

  function box(parent, x, y, w, hgt, label, off, cls) {
    el("rect", { x: x, y: y, width: w, height: hgt, rx: 3, "class": off ? "box-off" : (cls || "box") }, parent);
    text(parent, x + w / 2, y + hgt / 2 + 4, label, off ? "tm" : "t", "middle");
  }

  /* ------------------------------------------------------------------ */
  /* Figure 1: composition chain vs. residual stream, with layer removal */
  /* ------------------------------------------------------------------ */
  function composeFigure(root) {
    var N = 6;
    var removed = -1;
    var controls = h("div", "rs-controls", root);
    h("span", "rs-note", controls, "Remove a layer:");
    var buttons = [];
    function addBtn(label, idx) {
      var b = button(controls, label, function () {
        removed = idx;
        draw();
      });
      buttons.push({ b: b, idx: idx });
    }
    addBtn("none", -1);
    for (var i = 0; i < N; i++) addBtn("f" + (i + 1), i);

    var s = svg(root, 640, 290, "Function composition versus residual stream");

    function draw() {
      buttons.forEach(function (o) { o.b.setAttribute("aria-pressed", o.idx === removed ? "true" : "false"); });
      clear(s);

      text(s, 0, 16, "A · functions calling functions", "tm");
      var y1 = 52, bw = 56, bh = 30, x0 = 70, gap = 84;
      text(s, 30, y1 + 4, "x", "t", "middle");
      for (var i = 0; i < N; i++) {
        var bx = x0 + i * gap;
        var off = i === removed;
        var broken = removed >= 0 && i >= removed;
        arrow(s, (i === 0 ? 40 : bx - gap + bw), y1, bx - 2, y1, broken ? "sm dash" : "s");
        box(s, bx, y1 - bh / 2, bw, bh, "f" + (i + 1), off);
      }
      arrow(s, x0 + (N - 1) * gap + bw, y1, 600, y1, removed >= 0 ? "sm dash" : "s");
      text(s, 612, y1 + 4, removed >= 0 ? "?" : "y", removed >= 0 ? "ta" : "t");
      text(s, 320, y1 + 40, removed >= 0
        ? (removed + 1 < N ? "f" + (removed + 2) : "the output head") + " now gets inputs it never saw in training"
        : "y = f6(f5(f4(f3(f2(f1(x))))))", removed >= 0 ? "ta" : "tm", "middle");

      text(s, 0, 118, "B · layers reading from and writing into a shared stream", "tm");
      var sy = 225, ly = 150;
      el("line", { x1: 40, y1: sy, x2: 600, y2: sy, "class": "stream" }, s);
      text(s, 40, sy + 22, "embed", "tm", "middle");
      text(s, 600, sy + 22, "unembed", "tm", "middle");
      for (var j = 0; j < N; j++) {
        var bx2 = x0 + j * gap;
        var off2 = j === removed;
        var kind = j % 2 === 0 ? "attn" : "mlp";
        el("line", { x1: bx2 + 12, y1: sy - 3, x2: bx2 + 12, y2: ly + bh, "class": off2 ? "sm dash" : "s" }, s);
        el("line", { x1: bx2 + bw - 12, y1: ly + bh, x2: bx2 + bw - 12, y2: sy - 9, "class": off2 ? "sm dash" : "s" }, s);
        plus(s, bx2 + bw - 12, sy, 8, off2);
        box(s, bx2, ly, bw, bh, "f" + (j + 1), off2);
        text(s, bx2 + bw / 2, ly - 7, kind, "tm", "middle");
      }
      text(s, 320, 282, removed >= 0
        ? "f" + (removed + 1) + " is gone: one term less in the sum, the stream still flows"
        : "h_final = h_embed + f1(·) + f2(·) + … + f6(·)", removed >= 0 ? "ta" : "tm", "middle");
    }
    draw();
  }

  /* ------------------------------------------- */
  /* Figure 2: the unrolled view, path lengths    */
  /* ------------------------------------------- */
  function pathsFigure(root) {
    var L = 12;
    var deleted = false;
    var controls = h("div", "rs-controls", root);
    slider(controls, "layers L", 1, 40, 1, L, function (v) {
      L = v;
      if (s) draw();
      return String(v);
    });
    var del = button(controls, "delete one layer", function () {
      deleted = !deleted;
      draw();
    });
    var s = svg(root, 640, 250, "Distribution of path lengths in a residual network");
    var stats = h("div", "rs-stats", root);

    function binom(n, k) {
      if (k < 0 || k > n) return 0;
      var r = 1;
      for (var i = 1; i <= k; i++) r = r * (n - k + i) / i;
      return r;
    }

    function fmt(x) {
      if (x >= 1e6) return x.toExponential(2).replace("e+", "×10^");
      return Math.round(x).toLocaleString("en-US");
    }

    function draw() {
      del.setAttribute("aria-pressed", deleted ? "true" : "false");
      clear(s);
      var x0 = 50, x1 = 625, y0 = 20, y1 = 200;
      var total = Math.pow(2, L);
      var maxShare = 0, k;
      for (k = 0; k <= L; k++) maxShare = Math.max(maxShare, binom(L, k) / total);
      var bw = (x1 - x0) / (L + 1);
      el("line", { x1: x0, y1: y1, x2: x1, y2: y1, "class": "sm" }, s);
      el("line", { x1: x0, y1: y0, x2: x0, y2: y1, "class": "sm" }, s);
      text(s, x0 - 6, y0 + 4, (maxShare * 100).toFixed(maxShare < 0.1 ? 1 : 0) + "%", "tm", "end");
      text(s, x0 - 6, y1, "0", "tm", "end");
      for (k = 0; k <= L; k++) {
        var share = binom(L, k) / total;
        var hh = (share / maxShare) * (y1 - y0);
        var bx = x0 + k * bw + bw * 0.12;
        var w = bw * 0.76;
        if (!deleted) {
          el("rect", { x: bx, y: y1 - hh, width: w, height: hh, "class": "fa" }, s);
        } else {
          var keep = binom(L - 1, k) / total;
          var hk = (keep / maxShare) * (y1 - y0);
          el("rect", { x: bx, y: y1 - hh, width: w, height: hh - hk, "class": "box-off" }, s);
          el("rect", { x: bx, y: y1 - hk, width: w, height: hk, "class": "fa" }, s);
        }
        if (L <= 20 || k % Math.ceil(L / 20) === 0) text(s, bx + w / 2, y1 + 14, String(k), "tm", "middle");
      }
      text(s, (x0 + x1) / 2, y1 + 34, "path length (how many layers a path passes through)", "tm", "middle");

      var html = "<span>paths: <b>" + fmt(total) + "</b> (2^" + L + ")</span>" +
        "<span>typical length: <b>" + (L / 2).toFixed(L % 2 ? 1 : 0) + "</b> of " + L + "</span>";
      if (deleted) {
        html += "<span>paths that survive: <b>" + fmt(total / 2) + "</b> (50%)</span>" +
          "<span>plain network: <b>1</b> path, <b>0</b> survive</span>";
      } else {
        html += "<span>plain network: <b>1</b> path of length " + L + "</span>";
      }
      stats.innerHTML = html;
    }
    draw();
  }

  /* --------------------------------------------------- */
  /* Figure 3: toy model of stream growth / dilution      */
  /* --------------------------------------------------- */
  function dilutionFigure(root) {
    var L = 32, D = 256;
    var rho = 0.3;
    var controls = h("div", "rs-controls", root);
    slider(controls, "how aligned are the writes", 0, 1, 0.05, rho, function (v) {
      rho = v;
      if (s) draw();
      return v.toFixed(2);
    });
    var s = svg(root, 640, 320, "Toy model of residual stream norm growth");
    var stats = h("div", "rs-stats", root);

    var rand = mulberry32(7);
    var common = [], embed = [], noise = [];
    function unit(v) {
      var n = Math.sqrt(v.reduce(function (a, b) { return a + b * b; }, 0));
      return v.map(function (x) { return x / n; });
    }
    var i, l;
    for (i = 0; i < D; i++) { common.push(gaussian(rand)); embed.push(gaussian(rand)); }
    common = unit(common);
    embed = unit(embed);
    for (l = 0; l < L; l++) {
      var z = [];
      for (i = 0; i < D; i++) z.push(gaussian(rand));
      noise.push(unit(z));
    }

    function simulate() {
      var hvec = embed.slice();
      var norms = [1], rel = [];
      for (var l = 0; l < L; l++) {
        var u = [];
        for (var i = 0; i < D; i++) u.push(Math.sqrt(rho) * common[i] + Math.sqrt(1 - rho) * noise[l][i]);
        u = unit(u);
        var hn = Math.sqrt(hvec.reduce(function (a, b) { return a + b * b; }, 0));
        rel.push(1 / hn);
        for (i = 0; i < D; i++) hvec[i] += u[i];
        norms.push(Math.sqrt(hvec.reduce(function (a, b) { return a + b * b; }, 0)));
      }
      return { norms: norms, rel: rel };
    }

    function draw() {
      clear(s);
      var r = simulate();
      var x0 = 50, x1 = 620;
      var dx = (x1 - x0) / L;

      text(s, 0, 14, "stream size ‖h_l‖ after each layer (all writes have size 1)", "tm");
      var ya = 30, yb = 140, ymax = L + 1;
      el("line", { x1: x0, y1: yb, x2: x1, y2: yb, "class": "sm" }, s);
      el("line", { x1: x0, y1: ya, x2: x0, y2: yb, "class": "sm" }, s);
      text(s, x0 - 6, ya + 4, String(ymax), "tm", "end");
      text(s, x0 - 6, yb, "0", "tm", "end");
      function yN(v) { return yb - (v / ymax) * (yb - ya); }
      var pLin = "", pSqrt = "", pReal = "";
      for (l = 0; l <= L; l++) {
        var x = x0 + l * dx;
        pLin += (l ? "L" : "M") + x + "," + yN(l + 1);
        pSqrt += (l ? "L" : "M") + x + "," + yN(Math.sqrt(l + 1));
        pReal += (l ? "L" : "M") + x + "," + yN(r.norms[l]);
      }
      el("path", { d: pLin, "class": "sm dash" }, s);
      el("path", { d: pSqrt, "class": "sm dash" }, s);
      el("path", { d: pReal, "class": "sa" }, s);
      text(s, x1 + 4, yN(L + 1) + 4, "L", "tm");
      text(s, x1 + 4, yN(Math.sqrt(L + 1)) + 4, "√L", "tm");

      text(s, 0, 180, "how big each layer's write is, relative to the stream it lands in", "tm");
      var yc = 196, yd = 296;
      el("line", { x1: x0, y1: yd, x2: x1, y2: yd, "class": "sm" }, s);
      el("line", { x1: x0, y1: yc, x2: x0, y2: yd, "class": "sm" }, s);
      text(s, x0 - 6, yc + 4, "100%", "tm", "end");
      text(s, x0 - 6, yd, "0", "tm", "end");
      for (l = 0; l < L; l++) {
        var hh = r.rel[l] * (yd - yc);
        el("rect", { x: x0 + l * dx + dx * 0.15, y: yd - hh, width: dx * 0.7, height: hh, "class": "fa" }, s);
        if (l % 4 === 0) text(s, x0 + l * dx + dx / 2, yd + 14, String(l + 1), "tm", "middle");
      }
      stats.innerHTML = "<span>final ‖h‖: <b>" + r.norms[L].toFixed(1) + "</b></span>" +
        "<span>layer " + L + "'s write is <b>" + (r.rel[L - 1] * 100).toFixed(0) + "%</b> of the stream</span>";
    }
    draw();
  }

  /* ------------------------------------------- */
  /* Figure 4: wiring diagrams of the variants    */
  /* ------------------------------------------- */
  function variantsFigure(root) {
    var tabs = [
      { id: "res", label: "Residual" },
      { id: "hc", label: "Hyper-Connections" },
      { id: "mhc", label: "mHC" },
      { id: "attn", label: "AttnRes" },
      { id: "loop", label: "Looping" }
    ];
    var current = "res";
    var loops = 3;
    var bar = h("div", "rs-tabs", root);
    bar.setAttribute("role", "tablist");
    var btns = {};
    tabs.forEach(function (t) {
      var b = button(bar, t.label, function () { current = t.id; draw(); });
      b.setAttribute("role", "tab");
      btns[t.id] = b;
    });
    var extra = h("div", "rs-controls", root);
    var loopSlider = slider(extra, "loop iterations T", 1, 6, 1, loops, function (v) {
      loops = v;
      if (s) draw();
      return String(v);
    });
    var s = svg(root, 640, 250, "Wiring diagrams of residual stream variants");
    var cap = h("div", "rs-eq", root);

    var captions = {};
    root.parentNode.querySelectorAll("[data-rs-caption]").forEach(function (n) {
      captions[n.getAttribute("data-rs-caption")] = n;
      n.hidden = true;
      cap.appendChild(n);
    });

    var rand = mulberry32(3);
    var hcRes = [], mhcRes = [];
    for (var m = 0; m < 3; m++) {
      var a = [], raw = [];
      for (var i = 0; i < 4; i++) {
        a.push([]); raw.push([]);
        for (var j = 0; j < 4; j++) {
          a[i].push((i === j ? 1 : 0) + 0.55 * gaussian(rand));
          raw[i].push(Math.exp((i === j ? 1.6 : 0) + 0.6 * gaussian(rand)));
        }
      }
      hcRes.push(a);
      mhcRes.push(sinkhorn(raw, 20));
    }

    function stream(y) { el("line", { x1: 30, y1: y, x2: 610, y2: y, "class": "stream" }, s); }

    function drawResidual() {
      var sy = 200;
      stream(sy);
      for (var i = 0; i < 4; i++) {
        var bx = 80 + i * 135;
        el("line", { x1: bx + 14, y1: sy - 3, x2: bx + 14, y2: 104, "class": "s" }, s);
        el("line", { x1: bx + 66, y1: 104, x2: bx + 66, y2: sy - 9, "class": "s" }, s);
        plus(s, bx + 66, sy, 8);
        box(s, bx, 70, 80, 34, "f" + (i + 1));
      }
      text(s, 320, 238, "one lane, fixed weight 1 on every write", "tm", "middle");
    }

    function drawHC(mats, constrained) {
      var lanes = [150, 168, 186, 204];
      lanes.forEach(function (y) { el("line", { x1: 30, y1: y, x2: 610, y2: y, "class": "stream", style: "stroke-width:3" }, s); });
      for (var l = 0; l < 3; l++) {
        var bx = 70 + l * 185;
        box(s, bx + 30, 40, 70, 34, "f" + (l + 1));
        lanes.forEach(function (y, idx) {
          el("line", { x1: bx + 10, y1: y, x2: bx + 50, y2: 74, "class": "sm", style: "opacity:" + (0.35 + 0.15 * idx) }, s);
          el("line", { x1: bx + 80, y1: 74, x2: bx + 120, y2: y, "class": "sm", style: "opacity:" + (0.35 + 0.15 * idx) }, s);
        });
        var mx0 = bx + 130, mx1 = bx + 175;
        var M = mats[l];
        for (var i = 0; i < 4; i++) {
          for (var j = 0; j < 4; j++) {
            var wgt = M[i][j];
            var w = Math.min(6, Math.abs(wgt) * 3);
            if (w < 0.25) continue;
            el("line", {
              x1: mx0, y1: lanes[j], x2: mx1, y2: lanes[i],
              "class": wgt < 0 ? "salt" : "sa", style: "stroke-width:" + w.toFixed(2) + ";opacity:0.75"
            }, s);
          }
        }
        if (l === 0) {
          text(s, bx + 22, 104, "H_pre", "tm", "middle");
          text(s, bx + 108, 104, "H_post", "tm", "middle");
          text(s, mx0 + 22, 228, "H_res", "tm", "middle");
        }
      }
      var gains = mats.map(function (M) {
        return Math.max.apply(null, M.map(function (row) { return row.reduce(function (a, b) { return a + Math.abs(b); }, 0); }));
      });
      text(s, 320, 246, constrained
        ? "n = 4 lanes · every H_res row and column sums to 1 · max row sum: " + gains.map(function (g) { return g.toFixed(2); }).join(", ")
        : "n = 4 lanes · unconstrained H_res (blue = negative) · max row sum: " + gains.map(function (g) { return g.toFixed(2); }).join(", "),
        "tm", "middle");
    }

    function drawAttn() {
      var alpha = [0.18, 0.05, 0.07, 0.15, 0.55];
      var ny = 205;
      for (var i = 0; i <= 5; i++) {
        var nx = 50 + i * 108;
        el("circle", { cx: nx, cy: ny, r: 13, "class": i === 0 ? "fsoft" : "box" }, s);
        el("circle", { cx: nx, cy: ny, r: 13, "class": "s" }, s);
        text(s, nx, ny + 4, "v" + i, "t", "middle");
        if (i > 0) {
          var bx = nx - 40;
          box(s, bx, 60, 80, 32, "f" + i, false);
          el("line", { x1: nx, y1: 92, x2: nx, y2: ny - 14, "class": "s" }, s);
          if (i < 5) {
            for (var j = 0; j < i; j++) {
              var sx = 50 + j * 108;
              el("path", { d: "M" + sx + "," + (ny - 13) + " C" + sx + "," + 140 + " " + (bx + 12) + "," + 130 + " " + (bx + 12) + ",92", "class": "sr" }, s);
            }
          }
        }
      }
      var tx = 50 + 5 * 108 - 28;
      for (var k = 0; k < 5; k++) {
        var sx2 = 50 + k * 108;
        el("path", {
          d: "M" + sx2 + "," + (ny - 13) + " C" + sx2 + ",120 " + tx + ",130 " + tx + ",92",
          "class": "sa", style: "stroke-width:" + (0.6 + alpha[k] * 9).toFixed(2) + ";opacity:0.8"
        }, s);
        text(s, sx2 + 16, 172 - k * 2, "α=" + alpha[k].toFixed(2), "tm");
      }
      text(s, 50, 240, "v0 = embedding", "tm", "middle");
      text(s, 360, 30, "input to f5 = Σ α_i · v_i  (weights illustrative)", "tm", "middle");
    }

    function drawLoop() {
      var sy = 200;
      stream(sy);
      var blocks = [{ label: "prelude", cls: "box" }];
      for (var i = 0; i < loops; i++) blocks.push({ label: "R", cls: "box", shared: true });
      blocks.push({ label: "coda", cls: "box" });
      var span = 560 / blocks.length;
      var bw = Math.min(80, span - 14);
      blocks.forEach(function (b, idx) {
        var bx = 40 + idx * span + (span - bw) / 2;
        el("line", { x1: bx + 12, y1: sy - 3, x2: bx + 12, y2: 104, "class": "s" }, s);
        el("line", { x1: bx + bw - 12, y1: 104, x2: bx + bw - 12, y2: sy - 9, "class": "s" }, s);
        plus(s, bx + bw - 12, sy, 8);
        el("rect", { x: bx, y: 70, width: bw, height: 34, rx: 3, "class": b.shared ? "fsoft" : "box" }, s);
        el("rect", { x: bx, y: 70, width: bw, height: 34, rx: 3, "class": b.shared ? "sa" : "s" }, s);
        text(s, bx + bw / 2, 91, b.label, "t", "middle");
        if (b.shared) text(s, bx + bw / 2, 62, "t=" + idx, "tm", "middle");
      });
      text(s, 320, 30, "same weights R applied T = " + loops + " times · params fixed, depth = 2 + " + loops + " blocks", "tm", "middle");
      text(s, 320, 238, "each pass reads the stream and writes a refinement back into it", "tm", "middle");
    }

    function draw() {
      tabs.forEach(function (t) { btns[t.id].setAttribute("aria-selected", t.id === current ? "true" : "false"); });
      extra.style.display = current === "loop" ? "" : "none";
      clear(s);
      if (current === "res") drawResidual();
      if (current === "hc") drawHC(hcRes, false);
      if (current === "mhc") drawHC(mhcRes, true);
      if (current === "attn") drawAttn();
      if (current === "loop") drawLoop();
      for (var k in captions) captions[k].hidden = k !== current;
    }
    loopSlider.value = loops;
    draw();
  }

  /* ------------------------------------------- */
  /* Figure 5: Sinkhorn projection and depth gain */
  /* ------------------------------------------- */
  function sinkhorn(M, iters) {
    var A = M.map(function (r) { return r.slice(); });
    var n = A.length;
    for (var t = 0; t < iters; t++) {
      var i, j;
      for (j = 0; j < n; j++) {
        var cs = 0;
        for (i = 0; i < n; i++) cs += A[i][j];
        for (i = 0; i < n; i++) A[i][j] /= cs;
      }
      for (i = 0; i < n; i++) {
        var rs = A[i].reduce(function (a, b) { return a + b; }, 0);
        for (j = 0; j < n; j++) A[i][j] /= rs;
      }
    }
    return A;
  }

  function sinkhornFigure(root) {
    var n = 4;
    var seed = 11;
    var steps = 0;
    var raw;
    var controls = h("div", "rs-controls", root);
    button(controls, "one Sinkhorn step", function () { steps += 1; draw(); });
    button(controls, "run 20 steps", function () { steps = 20; draw(); });
    button(controls, "new random matrix", function () { seed += 1; steps = 0; init(); draw(); });
    var s = svg(root, 640, 290, "Sinkhorn-Knopp projection and composite gain over depth");

    function init() {
      var rand = mulberry32(seed);
      raw = [];
      for (var i = 0; i < n; i++) {
        raw.push([]);
        for (var j = 0; j < n; j++) raw[i].push(Math.exp(1.2 * gaussian(rand)));
      }
    }

    function matmul(A, B) {
      var C = [];
      for (var i = 0; i < n; i++) {
        C.push([]);
        for (var j = 0; j < n; j++) {
          var v = 0;
          for (var k = 0; k < n; k++) v += A[i][k] * B[k][j];
          C[i].push(v);
        }
      }
      return C;
    }

    function gain(M) {
      return Math.max.apply(null, M.map(function (r) { return r.reduce(function (a, b) { return a + Math.abs(b); }, 0); }));
    }

    function depthCurves() {
      var rand = mulberry32(seed * 97 + 1);
      var depth = 60;
      var I = [];
      for (var i = 0; i < n; i++) { I.push([]); for (var j = 0; j < n; j++) I[i].push(i === j ? 1 : 0); }
      var P = I, Q = I;
      var free = [], proj = [];
      for (var l = 0; l < depth; l++) {
        var Hf = [], Hr = [];
        for (i = 0; i < n; i++) {
          Hf.push([]); Hr.push([]);
          for (j = 0; j < n; j++) {
            var g = gaussian(rand);
            Hf[i].push((i === j ? 1 : 0) + 0.3 * g);
            Hr[i].push(Math.exp((i === j ? 2 : 0) + 0.5 * g));
          }
        }
        P = matmul(Hf, P);
        Q = matmul(sinkhorn(Hr, 20), Q);
        free.push(gain(P));
        proj.push(gain(Q));
      }
      return { free: free, proj: proj };
    }

    function draw() {
      clear(s);
      var A = sinkhorn(raw, steps);
      var cx = 20, cy = 40, c = 44;
      var maxV = 0;
      A.forEach(function (r) { r.forEach(function (v) { maxV = Math.max(maxV, v); }); });
      text(s, cx, 20, "4×4 mixing matrix · step " + steps, "tm");
      var colS = [0, 0, 0, 0];
      for (var i = 0; i < n; i++) {
        var rowS = 0;
        for (var j = 0; j < n; j++) {
          var v = A[i][j];
          rowS += v; colS[j] += v;
          el("rect", { x: cx + j * c, y: cy + i * c, width: c - 3, height: c - 3, rx: 2, "class": "fa", style: "opacity:" + (0.12 + 0.8 * v / maxV).toFixed(2) }, s);
          text(s, cx + j * c + (c - 3) / 2, cy + i * c + c / 2 + 2, v < 10 ? v.toFixed(2) : v.toFixed(0), "t", "middle");
        }
        text(s, cx + n * c + 8, cy + i * c + c / 2 + 2, "Σ " + rowS.toFixed(2), Math.abs(rowS - 1) < 0.01 ? "tm" : "ta");
      }
      for (j = 0; j < n; j++) text(s, cx + j * c + (c - 3) / 2, cy + n * c + 14, colS[j].toFixed(2), Math.abs(colS[j] - 1) < 0.01 ? "tm" : "ta", "middle");
      text(s, cx, cy + n * c + 34, "row sums (right), column sums (below)", "tm");

      var r = depthCurves();
      var x0 = 330, x1 = 620, y0 = 40, y1 = 230;
      var lo = -2, hi = 6;
      function yL(v) {
        var lv = Math.log(Math.max(v, 1e-9)) / Math.LN10;
        lv = Math.max(lo, Math.min(hi, lv));
        return y1 - (lv - lo) / (hi - lo) * (y1 - y0);
      }
      text(s, x0, 20, "composite gain over depth (log scale)", "tm");
      el("line", { x1: x0, y1: y1, x2: x1, y2: y1, "class": "sm" }, s);
      el("line", { x1: x0, y1: y0, x2: x0, y2: y1, "class": "sm" }, s);
      for (var e = lo; e <= hi; e += 2) {
        el("line", { x1: x0, y1: yL(Math.pow(10, e)), x2: x1, y2: yL(Math.pow(10, e)), "class": "sr" }, s);
        text(s, x0 - 5, yL(Math.pow(10, e)) + 4, e === 0 ? "1" : "10^" + e, "tm", "end");
      }
      var dx = (x1 - x0) / (r.free.length - 1);
      var pf = "", pp = "";
      r.free.forEach(function (v, k) { pf += (k ? "L" : "M") + (x0 + k * dx) + "," + yL(v); });
      r.proj.forEach(function (v, k) { pp += (k ? "L" : "M") + (x0 + k * dx) + "," + yL(v); });
      el("path", { d: pf, "class": "salt" }, s);
      el("path", { d: pp, "class": "sa" }, s);
      var fEnd = r.free[r.free.length - 1];
      text(s, x0 + 10, y0 + 4, "unconstrained · " + (fEnd >= 100 ? fEnd.toExponential(1).replace("e+", "×10^") : fEnd.toFixed(1)), "talt");
      text(s, x0 + 10, y0 + 20, "Sinkhorn-projected · " + r.proj[r.proj.length - 1].toFixed(3), "ta");
      text(s, (x0 + x1) / 2, y1 + 18, "layers (product of 60 random 4×4 mixing matrices)", "tm", "middle");
    }
    init();
    draw();
  }

  /* ------------------------------------------- */
  /* Figure 6: layer pruning results              */
  /* ------------------------------------------- */
  function pruningFigure(root) {
    var raw = root.getAttribute("data-points");
    var pts = [];
    try { pts = raw ? JSON.parse(raw) : []; } catch (e) { pts = []; }
    if (!pts.length) {
      h("p", "rs-note", root, "TODO: add your pruning results via the <code>data-points</code> attribute, e.g. <code>[{\"removed\":0,\"score\":0.64},{\"removed\":4,\"score\":0.62}]</code>.");
      return;
    }
    var s = svg(root, 640, 260, "Downstream score versus number of removed layers");
    var x0 = 60, x1 = 620, y0 = 20, y1 = 210;
    var maxX = Math.max.apply(null, pts.map(function (p) { return p.removed; }));
    var series = {};
    pts.forEach(function (p) {
      var k = p.series || "score";
      (series[k] = series[k] || []).push(p);
    });
    var ys = pts.map(function (p) { return p.score; });
    var floor = parseFloat(root.getAttribute("data-chance"));
    if (!isNaN(floor)) ys.push(floor);
    var lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys);
    var pad = (hi - lo) * 0.1 || 0.05;
    lo -= pad; hi += pad;
    function X(v) { return x0 + (v / (maxX || 1)) * (x1 - x0); }
    function Y(v) { return y1 - (v - lo) / (hi - lo) * (y1 - y0); }
    el("line", { x1: x0, y1: y1, x2: x1, y2: y1, "class": "sm" }, s);
    el("line", { x1: x0, y1: y0, x2: x0, y2: y1, "class": "sm" }, s);
    text(s, x0 - 6, Y(hi - pad) + 4, (hi - pad).toFixed(2), "tm", "end");
    text(s, x0 - 6, Y(lo + pad) + 4, (lo + pad).toFixed(2), "tm", "end");
    if (!isNaN(floor)) {
      el("line", { x1: x0, y1: Y(floor), x2: x1, y2: Y(floor), "class": "sm dash" }, s);
      text(s, x1, Y(floor) - 5, "chance", "tm", "end");
    }
    var classes = ["sa", "salt", "s"];
    Object.keys(series).forEach(function (k, idx) {
      var arr = series[k].sort(function (a, b) { return a.removed - b.removed; });
      var d = arr.map(function (p, i) { return (i ? "L" : "M") + X(p.removed) + "," + Y(p.score); }).join("");
      el("path", { d: d, "class": classes[idx % 3] }, s);
      arr.forEach(function (p) { el("circle", { cx: X(p.removed), cy: Y(p.score), r: 3, "class": idx === 0 ? "fa" : (idx === 1 ? "falt" : "fm") }, s); });
      text(s, X(arr[arr.length - 1].removed), Y(arr[arr.length - 1].score) - 8, k, idx === 0 ? "ta" : "tm", "end");
    });
    for (var t = 0; t <= maxX; t += Math.max(1, Math.round(maxX / 8))) text(s, X(t), y1 + 15, String(t), "tm", "middle");
    text(s, (x0 + x1) / 2, y1 + 36, "layers removed", "tm", "middle");
  }

  var registry = {
    compose: composeFigure,
    paths: pathsFigure,
    dilution: dilutionFigure,
    variants: variantsFigure,
    sinkhorn: sinkhornFigure,
    pruning: pruningFigure
  };

  /* ------------------------------------------------------------- */
  /* Scroll companion: a schematic that advances with the reader    */
  /* ------------------------------------------------------------- */
  var STAGES = {
    intro: { title: "Input", text: "A token enters as an embedding. The stream is empty so far." },
    compose: { title: "Ch. 1 · Read and write", text: "Each layer reads the stream and adds its result back." },
    paths: { title: "Ch. 2 · Many paths", text: "Every layer can be used or skipped: 2^8 = 256 paths through 8 layers." },
    prune: { title: "Ch. 2 · Pruning", text: "Two layers removed. Two terms fewer in the sum, the stream still flows." },
    lens: { title: "Ch. 2 · Logit lens", text: "Read out the stream after each layer: the guess gets sharper with depth." },
    dilution: { title: "Ch. 3 · Dilution", text: "The stream keeps growing, so each new write is a smaller relative change." },
    engineer: { title: "Ch. 4 · Engineering", text: "Same stream, now let's change how it is wired." },
    hc: { title: "Ch. 4 · Hyper-Connections", text: "Four lanes with learned, unconstrained mixing between layers." },
    mhc: { title: "Ch. 4 · mHC", text: "Mixing restricted to doubly stochastic matrices: no amplification." },
    attnres: { title: "Ch. 4 · AttnRes", text: "The current layer attends over all earlier outputs (weights illustrative)." },
    loop: { title: "Ch. 4 · Looping", text: "The middle layers become one shared block, applied T times." },
    backbone: { title: "Ch. 5 · Output", text: "The stream reaches the unembedding and becomes a prediction." }
  };

  function companion() {
    var markers = Array.prototype.slice.call(document.querySelectorAll("[data-rs-stage]"));
    var endMarker = document.querySelector("[data-rs-stage-end]");
    if (!markers.length) return;

    var rail = h("aside", "rs-fig rs-rail", document.body);
    rail.setAttribute("aria-hidden", "true");
    var rs = svg(rail, 170, 600, "Residual stream schematic that follows the reading position");
    var cap = h("div", "rs-rail-cap", rail);

    var strip = h("div", "rs-fig rs-strip", document.body);
    strip.setAttribute("aria-hidden", "true");
    var ss = svg(strip, 360, 34, "Reading progress through the residual stream");
    var scap = h("div", "rs-strip-cap", strip);

    var NL = 8;
    var SX = 66, Y_EMB = 62, Y_OUT = 540;
    var layerY = [];
    for (var i = 0; i < NL; i++) layerY.push(110 + i * (380 / (NL - 1)));
    var hcMix = [], rand = mulberry32(5);
    for (i = 0; i < NL; i++) {
      var row = [];
      for (var k = 0; k < 6; k++) row.push(gaussian(rand));
      hcMix.push(row);
    }

    function measure() {
      var refLine = window.innerHeight * 0.4;
      var pos = [];
      markers.forEach(function (m) { pos.push(m.getBoundingClientRect().top - refLine); });
      var endPos = endMarker ? endMarker.getBoundingClientRect().top - refLine : null;
      var idx = 0;
      for (var j = 0; j < pos.length; j++) if (pos[j] <= 0) idx = j;
      var start = pos[idx];
      var next = idx + 1 < pos.length ? pos[idx + 1] : endPos;
      var p = 0;
      if (pos[0] > 0) p = 0;
      else if (next !== null && next > start) p = Math.max(0, Math.min(1, -start / (next - start)));
      else p = 1;
      var last = markers.length - 1;
      var progress = Math.min(1, (idx + p) / last);
      return { stage: markers[idx].getAttribute("data-rs-stage"), p: p, progress: progress };
    }

    function streamWidth(i, stage) {
      return stage === "dilution" ? 2.5 + i * 1.3 : 2.5 + i * 0.45;
    }

    function drawRail(st) {
      clear(rs);
      var stage = st.stage;
      var dotY = Y_EMB + st.progress * (Y_OUT - Y_EMB);
      var lanes = stage === "hc" || stage === "mhc";
      var pruned = stage === "prune" ? [3, 4] : [];
      var loopBlock = stage === "loop";
      var current = -1;
      for (var i = 0; i < NL; i++) if (layerY[i] <= dotY + 2) current = i;

      text(rs, SX, Y_EMB - 20, "embed “the”", "tm", "middle");
      var outLit = st.progress >= 0.999;
      text(rs, SX, Y_OUT + 30, outLit ? "next: “stream”" : "unembed", outLit ? "ta" : "tm", "middle");

      var pts = [Y_EMB].concat(layerY).concat([Y_OUT]);
      for (var s = 0; s < pts.length - 1; s++) {
        var y1 = pts[s], y2 = pts[s + 1];
        var w = streamWidth(Math.max(0, s - 0), stage);
        var lit = y2 <= dotY;
        var partial = !lit && y1 < dotY;
        var offs = lanes ? [-9, -3, 3, 9] : [0];
        offs.forEach(function (o) {
          var ww = lanes ? 1.8 : w;
          el("line", { x1: SX + o, y1: y1, x2: SX + o, y2: y2, "class": "sr", style: "stroke-width:" + ww }, rs);
          if (lit || partial) {
            el("line", {
              x1: SX + o, y1: y1, x2: SX + o, y2: lit ? y2 : dotY,
              "class": "sa", style: "stroke-linecap:round;stroke-width:" + ww
            }, rs);
          }
        });
        if (lanes && s >= 1 && s < NL && y2 <= dotY) {
          var ym = (y1 + y2) / 2;
          for (var a = 0; a < 4; a++) {
            var b = stage === "hc" ? Math.abs(Math.round(hcMix[s][a] * 1.5)) % 4 : (a + 1) % 4;
            var wt = stage === "hc" ? Math.min(3.2, 0.5 + Math.abs(hcMix[s][a + 1]) * 1.6) : 1.1;
            el("line", {
              x1: SX - 9 + a * 6, y1: ym + 7, x2: SX - 9 + b * 6, y2: ym - 7,
              "class": stage === "hc" && hcMix[s][a + 2] < -0.6 ? "salt" : "sa",
              style: "stroke-width:" + wt.toFixed(2) + ";opacity:0.8"
            }, rs);
          }
        }
      }

      for (i = 0; i < NL; i++) {
        var y = layerY[i];
        var passed = y <= dotY + 2;
        var off = pruned.indexOf(i) >= 0;
        var inLoop = loopBlock && i >= 2 && i <= 5;
        var kind = i % 2 === 0 ? "attn" : "mlp";
        var bx = 104, bw = 54, bh = 26;
        var wClass = off ? "sm dash" : (passed ? "sa" : "sr");
        var writeW = stage === "dilution" ? Math.max(0.6, 2.6 / (1 + 0.45 * i)) : 1.6;
        var edge = lanes ? SX + 11 : SX;
        if (!inLoop) {
          el("line", { x1: edge, y1: y - 7, x2: bx, y2: y - 7, "class": off ? "sm dash" : (passed ? "s" : "sr") }, rs);
          el("line", { x1: bx, y1: y + 7, x2: edge + (lanes ? 0 : 6), y2: y + 7, "class": wClass, style: "stroke-width:" + writeW.toFixed(2) }, rs);
          if (!lanes && !off) plus(rs, SX, y + 7, 5, !passed);
          var isCur = i === current && (stage === "compose" || stage === "attnres");
          el("rect", { x: bx, y: y - bh / 2, width: bw, height: bh, rx: 3, "class": off ? "box-off" : (isCur ? "fsoft" : "box") }, rs);
          if (!off) el("rect", { x: bx, y: y - bh / 2, width: bw, height: bh, rx: 3, "class": isCur ? "sa" : (passed ? "s" : "sm") }, rs);
          text(rs, bx + bw / 2, y + 4, off ? "cut" : kind, off || !passed ? "tm" : "t", "middle");
        }
        if (stage === "lens" && passed) {
          var sharp = 0.2 + i * 0.85;
          var raw = [sharp, sharp * 0.35, 0.25].map(Math.exp);
          var tot = raw[0] + raw[1] + raw[2];
          raw.forEach(function (v, n) {
            var hh = (v / tot) * 22;
            el("rect", { x: 14 + n * 9, y: y + 8 - hh, width: 7, height: hh, "class": n === 0 ? "fa" : "fm" }, rs);
          });
          el("line", { x1: 44, y1: y, x2: SX - 6, y2: y, "class": "sm dash" }, rs);
        }
      }

      if (loopBlock) {
        var yTopB = layerY[2] - 15, yBotB = layerY[5] + 15;
        var T = 1 + Math.min(3, Math.floor(st.p * 4));
        el("line", { x1: SX, y1: layerY[2] - 7, x2: 104, y2: layerY[2] - 7, "class": "s" }, rs);
        el("line", { x1: 104, y1: layerY[5] + 7, x2: SX + 6, y2: layerY[5] + 7, "class": "sa" }, rs);
        plus(rs, SX, layerY[5] + 7, 5, false);
        el("rect", { x: 104, y: yTopB, width: 54, height: yBotB - yTopB, rx: 3, "class": "fsoft" }, rs);
        el("rect", { x: 104, y: yTopB, width: 54, height: yBotB - yTopB, rx: 3, "class": "sa" }, rs);
        text(rs, 131, (yTopB + yBotB) / 2 - 4, "R", "ta", "middle");
        text(rs, 131, (yTopB + yBotB) / 2 + 14, "× " + T, "t", "middle");
        el("path", { d: "M158," + (yTopB + 20) + " C176," + (yTopB + 20) + " 176," + (yBotB - 20) + " 158," + (yBotB - 20), "class": "sa" }, rs);
      }

      if (stage === "paths") {
        for (i = 0; i < NL; i += 2) {
          var ya = layerY[i] - 14, yb = layerY[i] + 14;
          el("path", { d: "M" + (SX - 4) + "," + ya + " C" + (SX - 34) + "," + ya + " " + (SX - 34) + "," + yb + " " + (SX - 4) + "," + yb, "class": "sm dash" }, rs);
        }
      }

      if (stage === "attnres" && current >= 1) {
        var targetY = layerY[current] - 7;
        for (var j = -1; j < current; j++) {
          var srcY = j < 0 ? Y_EMB + 4 : layerY[j] + 7;
          var alpha = j === current - 1 ? 0.5 : (j < 0 ? 0.2 : 0.3 / Math.max(1, current - 1));
          el("path", {
            d: "M" + (SX - 6) + "," + srcY + " C" + (SX - 46) + "," + srcY + " " + (SX - 46) + "," + targetY + " " + (SX - 6) + "," + targetY,
            "class": "sa", style: "opacity:0.75;stroke-width:" + (0.5 + alpha * 6).toFixed(2)
          }, rs);
        }
      }

      el("circle", { cx: SX, cy: dotY, r: 7, "class": "fa", style: "stroke:var(--body-bg,#fbfaf6);stroke-width:2" }, rs);

      var info = STAGES[stage] || { title: "", text: "" };
      cap.innerHTML = "<b>" + info.title + "</b><br>" + info.text;
    }

    function drawStrip(st) {
      clear(ss);
      var x0 = 14, x1 = 346, y = 17;
      var dotX = x0 + st.progress * (x1 - x0);
      el("line", { x1: x0, y1: y, x2: x1, y2: y, "class": "sr", style: "stroke-width:3" }, ss);
      el("line", { x1: x0, y1: y, x2: dotX, y2: y, "class": "sa", style: "stroke-width:3;stroke-linecap:round" }, ss);
      for (var i = 0; i < NL; i++) {
        var x = x0 + (i + 1) * (x1 - x0) / (NL + 1);
        var off = st.stage === "prune" && (i === 3 || i === 4);
        el("rect", { x: x - 6, y: y - 6, width: 12, height: 12, rx: 2, "class": off ? "box-off" : (x <= dotX ? "fa" : "box") }, ss);
      }
      el("circle", { cx: dotX, cy: y, r: 5, "class": "fa", style: "stroke:var(--body-bg,#fbfaf6);stroke-width:2" }, ss);
      var info = STAGES[st.stage] || { title: "" };
      scap.textContent = info.title;
    }

    var lastKey = "";
    var pending = false;
    function update() {
      pending = false;
      var st = measure();
      var key = st.stage + ":" + st.progress.toFixed(3) + ":" + (st.stage === "loop" ? Math.floor(st.p * 4) : "");
      if (key === lastKey) return;
      lastKey = key;
      drawRail(st);
      drawStrip(st);
    }
    function schedule() {
      if (!pending) {
        pending = true;
        if (document.hidden) window.setTimeout(update, 16);
        else window.requestAnimationFrame(update);
      }
    }
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    update();
  }

  function boot() {
    document.body.classList.add("rs-companion");
    try { companion(); } catch (e) { if (window.console) console.warn("residual stream companion:", e); }
    document.querySelectorAll("[data-rs-fig]").forEach(function (root) {
      var fn = registry[root.getAttribute("data-rs-fig")];
      if (!fn) return;
      var body = h("div", "", null);
      var cap = root.querySelector("figcaption");
      root.insertBefore(body, cap || null);
      try { fn(body); } catch (e) { body.textContent = "Figure failed to render: " + e.message; }
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
