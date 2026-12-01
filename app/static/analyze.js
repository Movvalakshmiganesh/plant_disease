(function () {
  var $ = function (id) { return document.getElementById(id); };
  var lastResult = null, chosen = null, stream = null, liveTimer = null, busy = false;
  var drop = $("drop"), file = $("file"), btn = $("analyze"), msg = $("msg");
  var HKEY = "plantscan-history-v1";

  /* ---------- helpers ---------- */
  function setMsg(t) { msg.textContent = t || ""; }
  function thumb(src, cb) { // small data-URL thumbnail for history
    var img = new Image();
    img.onload = function () {
      var c = document.createElement("canvas"), s = 96, m = Math.min(img.width, img.height);
      c.width = c.height = s;
      c.getContext("2d").drawImage(img, (img.width - m) / 2, (img.height - m) / 2, m, m, 0, 0, s, s);
      cb(c.toDataURL("image/jpeg", 0.6));
    };
    img.onerror = function () { cb(""); };
    img.src = src;
  }

  /* ---------- file selection ---------- */
  function showPreview(url) {
    $("preview").src = url; $("preview").hidden = false;
    $("drop-text").hidden = true;
  }
  function setFile(f) {
    setMsg("");
    if (!f) return false;
    if (!/^image\//.test(f.type)) { setMsg("Please choose an image file (JPG or PNG)."); return false; }
    if (f.size > 8 * 1024 * 1024) { setMsg("That image is over 8 MB. Please use a smaller one."); return false; }
    stopCamera();
    chosen = f;
    showPreview(URL.createObjectURL(f));
    btn.disabled = false;
    return true;
  }
  file.addEventListener("change", function () { if (setFile(file.files[0])) analyse(); });
  ["dragenter", "dragover"].forEach(function (ev) { drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.add("over"); }); });
  ["dragleave", "drop"].forEach(function (ev) { drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.remove("over"); }); });
  drop.addEventListener("drop", function (e) { if (setFile(e.dataTransfer.files[0])) analyse(); });
  btn.addEventListener("click", function () { analyse(); });

  /* ---------- prediction ---------- */
  function send(blob, name, explain) {
    var fd = new FormData();
    if (explain) fd.append("explain", "1");
    fd.append("image", blob, name || "leaf.jpg");
    return fetch("/predict", { method: "POST", body: fd }).then(function (r) {
      return r.json().then(function (j) { if (!r.ok) throw new Error(j.error || "Something went wrong."); return j; });
    });
  }
  function analyse() {
    if (!chosen || busy) return;
    busy = true; btn.disabled = true; btn.textContent = "Analysing...";
    $("result").classList.add("loading"); $("result").hidden = false;
    setMsg("");
    var f = chosen;
    send(f, f.name, true).then(function (j) {
      render(j, false);
      thumb(URL.createObjectURL(f), function (t) { addHistory(j, t); });
    }).catch(function (e) {
      $("result").hidden = true;
      setMsg(e.message === "Failed to fetch" ? "Could not reach the server. If it was idle, wait a few seconds and try again." : e.message);
    }).finally(function () {
      busy = false; btn.disabled = false; btn.textContent = "Analyse leaf";
      $("result").classList.remove("loading");
    });
  }

  /* ---------- rendering ---------- */
  function li(text, right) {
    var l = document.createElement("li"), a = document.createElement("span");
    a.textContent = text; l.appendChild(a);
    if (right !== undefined) { var c = document.createElement("span"); c.textContent = right; l.appendChild(c); }
    return l;
  }
  function render(j, live) {
    var p = j.prediction, pct = Math.round(j.confidence * 100);
    $("result").hidden = false;
    var b = $("r-badge");
    b.textContent = (live ? "● LIVE · " : "") + (p.healthy ? "Looks healthy" : "Disease detected");
    b.className = "badge " + (p.healthy ? "ok" : "bad") + (live ? " live" : "");
    $("r-title").textContent = p.crop + ": " + p.disease;
    $("r-conf").textContent = pct + "%";
    requestAnimationFrame(function () { $("r-bar").style.width = pct + "%"; });
    var w = $("r-warn");
    if (j.low_confidence) { w.hidden = false; w.textContent = "Low confidence. Try a closer, sharper photo of one leaf in good light, and check the other possibilities below."; }
    else w.hidden = true;
    $("r-about").textContent = p.healthy ? "No disease pattern was recognised on this leaf." : p.about;
    var ul = $("r-actions"); ul.innerHTML = "";
    (p.healthy ? ["Keep monitoring the plant regularly.", "Water at the base and keep good airflow."] : p.actions).forEach(function (a) { ul.appendChild(li(a)); });
    var al = $("r-alts"); al.innerHTML = "";
    j.top3.slice(1).forEach(function (t) { al.appendChild(li(t.crop + ": " + t.disease, Math.round(t.probability * 100) + "%")); });
    var att = $("r-att-wrap");
    if (j.attention && !live) { $("r-att").src = j.attention; att.hidden = false; } else att.hidden = true;
    $("r-feedback").hidden = live; $("r-fb-msg").textContent = "";
    $("r-accept").disabled = false;
    lastResult = j;
    if (!live) $("result").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  /* ---------- accept / expert review ---------- */
  $("r-accept").addEventListener("click", function () {
    var h = readHistory();
    if (h.length) { h[0].accepted = true; writeHistory(h); renderHistory(); }
    $("r-accept").disabled = true;
    $("r-fb-msg").textContent = "Diagnosis accepted and saved in Recent scans.";
  });
  $("r-expert").addEventListener("click", function () {
    $("r-fb-msg").textContent = "Please show this report to your local agricultural officer or Krishi Vigyan Kendra (KVK) for expert confirmation before treating.";
  });

  /* ---------- camera + live scan ---------- */
  var cam = $("cam"), camBtn = $("cam-btn"), camBar = $("cam-bar"), liveBtn = $("live-btn"), snapBtn = $("snap-btn");
  function frameBlob() {
    return new Promise(function (res) {
      var c = document.createElement("canvas"), w = cam.videoWidth, h = cam.videoHeight, k = Math.min(1, 640 / Math.max(w, h));
      c.width = Math.round(w * k); c.height = Math.round(h * k);
      c.getContext("2d").drawImage(cam, 0, 0, c.width, c.height);
      c.toBlob(res, "image/jpeg", 0.85);
    });
  }
  function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { setMsg("Camera isn't available in this browser."); return; }
    navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false }).then(function (s) {
      stream = s; cam.srcObject = s; cam.hidden = false; camBar.hidden = false;
      $("preview").hidden = true; $("drop-text").hidden = true; camBtn.textContent = "Close camera";
      setMsg("");
    }).catch(function () { setMsg("Camera access was blocked. Allow it in the browser, or upload a photo instead."); });
  }
  function stopCamera() {
    setLive(false);
    if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
    cam.hidden = true; camBar.hidden = true; camBtn.textContent = "Use camera";
    if (!chosen) $("drop-text").hidden = false; else $("preview").hidden = false;
  }
  function setLive(on) {
    if (liveTimer) { clearInterval(liveTimer); liveTimer = null; }
    liveBtn.classList.toggle("on", on);
    liveBtn.textContent = on ? "Live scan: on" : "Live scan: off";
    if (on) {
      var tick = function () {
        if (busy || !stream || !cam.videoWidth) return;
        busy = true;
        frameBlob().then(function (b) { return send(b, "frame.jpg"); })
          .then(function (j) { render(j, true); })
          .catch(function () {})
          .finally(function () { busy = false; });
      };
      tick(); liveTimer = setInterval(tick, 2500);
    }
  }
  camBtn.addEventListener("click", function () { stream ? stopCamera() : startCamera(); });
  liveBtn.addEventListener("click", function () { setLive(!liveTimer); });
  snapBtn.addEventListener("click", function () {
    if (!cam.videoWidth) return;
    frameBlob().then(function (b) {
      var f = new File([b], "capture.jpg", { type: "image/jpeg" });
      setFile(f); analyse();
    });
  });

  /* ---------- samples ---------- */
  function loadSamples() {
    fetch("samples/samples.json").then(function (r) { return r.json(); }).then(function (list) {
      var box = $("samples");
      list.forEach(function (s) {
        var b = document.createElement("button");
        b.type = "button"; b.className = "sample";
        b.innerHTML = '<img loading="lazy"><span></span>';
        b.querySelector("img").src = "samples/" + s.file;
        b.querySelector("img").alt = s.label + " leaf";
        b.querySelector("span").textContent = s.label;
        b.addEventListener("click", function () {
          fetch("samples/" + s.file).then(function (r) { return r.blob(); }).then(function (blob) {
            if (setFile(new File([blob], s.file, { type: "image/jpeg" }))) {
              analyse();
              $("diagnose").scrollIntoView({ behavior: "smooth", block: "start" });
            }
          });
        });
        box.appendChild(b);
      });
      $("samples-wrap").hidden = !list.length;
    }).catch(function () {});
  }

  /* ---------- scan history (this browser only) ---------- */
  function readHistory() { try { return JSON.parse(localStorage.getItem(HKEY)) || []; } catch (e) { return []; } }
  function writeHistory(h) { try { localStorage.setItem(HKEY, JSON.stringify(h)); } catch (e) {} }
  function addHistory(j, t) {
    var h = readHistory();
    h.unshift({ t: t, crop: j.prediction.crop, disease: j.prediction.disease, healthy: j.prediction.healthy,
                conf: Math.round(j.confidence * 100), at: Date.now() });
    writeHistory(h.slice(0, 8));
    renderHistory();
  }
  function renderHistory() {
    var h = readHistory(), box = $("history");
    box.innerHTML = "";
    $("history-wrap").hidden = !h.length;
    h.forEach(function (e) {
      var d = document.createElement("div"); d.className = "h-item";
      var im = document.createElement("img"); im.alt = ""; if (e.t) im.src = e.t;
      var tx = document.createElement("div");
      var a = document.createElement("strong"); a.textContent = e.crop + ": " + e.disease;
      var c = document.createElement("small");
      c.textContent = (e.accepted ? "accepted · " : "") + e.conf + "% · " + new Date(e.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      var s = document.createElement("span"); s.className = "dot " + (e.healthy ? "ok" : "bad");
      tx.appendChild(a); tx.appendChild(c); d.appendChild(im); d.appendChild(tx); d.appendChild(s);
      box.appendChild(d);
    });
  }
  $("history-clear").addEventListener("click", function () { writeHistory([]); renderHistory(); });

  loadSamples();
  renderHistory();
  window.addEventListener("pagehide", stopCamera);
})();
