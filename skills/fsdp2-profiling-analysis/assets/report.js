// No report string is interpolated into this program. Controls work offline.
(() => {
  "use strict";
  const get = id => document.getElementById(id);
  const links = [...document.querySelectorAll("nav .link")];
  function highlight() {
    const current = links.filter(a => document.querySelector(a.hash).getBoundingClientRect().top <= 140).pop() || links[0];
    for (const a of links) a.classList.toggle("active", a === current);
  }
  document.querySelector('nav [href="#details"]').onclick = () => { get("details").open = true; };
  window.addEventListener("scroll", highlight, {passive: true});
  highlight();
  if (!get("subject")) return;

  const bars = [...document.querySelectorAll("#micros .micro")];
  const values = bars.map(b => b.dataset.times.split(" ").map(Number));
  const subject = get("subject"), ref = get("reference"), phase = get("period");
  const labels = bars.map(b => b.firstElementChild.textContent);
  const format = x => Math.abs(x) < 1e-12 ? "0.000" :
    (Math.abs(x) < 0.001 ? Number(x.toPrecision(4)).toString() : x.toFixed(3));
  function element(tag, value) {
    const x = document.createElement(tag);
    if (value !== undefined) x.textContent = value;
    return x;
  }
  function draw() {
    const a = Number(subject.value);
    for (const o of ref.options) o.disabled = Number(o.value) === a;
    if (Number(ref.value) === a) ref.value = "-1";
    const b = Number(ref.value);
    const off = phase.selectedIndex * 4;
    const rows = values.map(row => row.slice(off, off + 4));
    const peak = rows.reduce((v, r) => Math.max(v, r[0]), 0) || 1;
    bars.forEach((bar, j) => {
      bar.classList.toggle("pick", j === a);
      bar.classList.toggle("ref", j === b);
      bar.setAttribute("aria-pressed", String(j === a));
      bar.querySelectorAll("i").forEach((v, k) => { v.style.width = rows[j][k + 1] / peak * 100 + "%"; });
      bar.querySelector("em").textContent = format(rows[j][0]);
      bar.title = ["总时长", "计算", "未掩盖通信", "空闲"].map((k, i) => k + " " + format(rows[j][i]) + " s").join(" · ");
    });
    const base = b >= 0 ? rows[b] : rows[a].map((_, k) =>
      rows.reduce((sum, row, j) => sum + (j === a ? 0 : row[k]), 0) / (rows.length - 1));
    const table = element("table");
    const header = table.createTHead().insertRow();
    ["指标 / s", "所选", "对照", "差值"].forEach(s => header.append(element("th", s)));
    const body = table.createTBody();
    ["总时长", "计算", "未掩盖通信", "Free"].forEach((label, i) => {
      const tr = body.insertRow(), delta = rows[a][i] - base[i];
      [label, format(rows[a][i]), format(base[i]), (delta > 1e-12 ? "+" : "") + format(delta)]
        .forEach(v => tr.append(element("td", v)));
    });
    const container = element("div");
    container.className = "scroll";
    container.append(table);
    get("differences").replaceChildren(element("b",
      "微步 " + labels[a] + " 对 " + (b < 0 ? "其余均值" : "微步 " + labels[b]) +
      " · " + phase.selectedOptions[0].text), container);
  }
  function reset() {
    const slow = values.reduce((best, v, i) => v[0] > values[best][0] ? i : best, 0);
    const distance = j => j === slow ? Infinity : Math.abs(values[j][1] - values[slow][1]);
    const reference = values.reduce((best, _, j) => distance(j) < distance(best) ? j : best, 0);
    subject.value = String(slow);
    ref.value = String(reference);
    phase.selectedIndex = 0;
    draw();
  }
  ref.add(new Option("其余均值", "-1"));
  bars.forEach((bar, j) => {
    subject.add(new Option(labels[j], j));
    ref.add(new Option(labels[j], j));
    bar.onclick = () => { subject.value = String(j); draw(); };
  });
  for (const field of [subject, ref, phase]) field.onchange = draw;
  get("restore").onclick = reset;
  reset();
})();
