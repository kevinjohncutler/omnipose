// Ported from docs/_static/custom.js (click-to-zoom, wheel zoom, drag pan) and path-segments.js.
(() => {
  // --- sinebow-colored dotted module paths (path-segments.js) ---
  const sinebow = (t) => {
    const c = (o) => Math.round(255 * (0.5 + 0.5 * Math.sin(2 * Math.PI * (t + o / 3))));
    return `rgb(${c(0)}, ${c(1)}, ${c(2)})`;
  };
  const colorPath = (node) => {
    const text = node.textContent || '';
    const segs = text.split('.').filter(Boolean);
    if (segs.length <= 1) return;
    const frag = document.createDocumentFragment();
    const count = segs.length + 1;
    segs.forEach((seg, i) => {
      const s = document.createElement('span');
      s.className = 'omnipose-path-seg';
      s.style.color = sinebow(i / count);
      s.textContent = seg;
      frag.appendChild(s);
      if (i < segs.length - 1) {
        const d = document.createElement('span');
        d.className = 'omnipose-path-dot';
        d.textContent = '.';
        frag.appendChild(d);
      }
    });
    node.textContent = '';
    node.appendChild(frag);
  };
  document.querySelectorAll('h1.omni-path, h1#_top').forEach((h) => {
    if (/^omnipose(\.\w+)+$/.test(h.textContent.trim())) colorPath(h);
  });

  // --- sidebar: a group whose first entry is its own overview page (In a notebook) links from its label,
  // like a Furo toctree caption; the overview entry itself is hidden in CSS (sidebar-colors.css) ---
  document.querySelectorAll('.sidebar-content details').forEach((d) => {
    const ov = d.querySelector(':scope > ul > li > a[href="/notebook/"]');
    const lab = d.querySelector(':scope > summary .group-label .large');
    if (!ov || !lab) return;
    const a = document.createElement('a');
    a.href = '/notebook/'; a.className = 'omni-group-link'; a.textContent = lab.textContent;
    if (ov.getAttribute('aria-current') === 'page') a.setAttribute('aria-current', 'page');
    lab.textContent = ''; lab.appendChild(a);
  });

  // --- lightbox (custom.js): blurred backdrop; scroll or pinch zooms at the cursor; drag pans; pixels stay
  // sharp above 1x; h resets; Esc, double-click, or a click on the backdrop closes ---
  const SCROLL_RATE = 0.002;  // wheel / two-finger scroll: about 1.22x per 100 px of scroll
  const PINCH_RATE = 0.01;    // trackpad pinch arrives as ctrl+wheel with ~10x smaller deltas; this tracks the fingers
  const MIN = 1, MAX = 40;
  const open = (img) => {
    const box = document.createElement('div');
    box.className = 'omni-lightbox';
    const big = document.createElement('img');
    big.src = img.currentSrc || img.src; big.alt = img.alt || ''; big.draggable = false;
    box.appendChild(big);
    document.body.appendChild(box);
    let scale = 1, x = 0, y = 0;
    const apply = () => {
      big.style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
      big.style.imageRendering = scale > 1 ? 'pixelated' : 'auto';
    };
    const zoomAt = (cx, cy, k) => {
      const ns = Math.min(MAX, Math.max(MIN, scale * k));
      const r = big.getBoundingClientRect();
      const px = cx - r.left, py = cy - r.top;
      x -= px * (ns / scale - 1); y -= py * (ns / scale - 1); scale = ns;
      if (scale === MIN) { x = 0; y = 0; }
      apply();
    };
    const close = () => { box.remove(); document.removeEventListener('keydown', onKey); };
    const onKey = (e) => {
      if (e.key === 'Escape') close();
      else if (e.key === 'h') { scale = 1; x = 0; y = 0; apply(); }
    };
    document.addEventListener('keydown', onKey);

    // mouse wheel, trackpad scroll, and trackpad pinch (Chrome, Firefox, Edge send pinch as ctrl+wheel)
    let gesturing = false;
    box.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (gesturing) return;  // Safari: the gesture events below handle the pinch
      const d = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? innerHeight : 1);
      zoomAt(e.clientX, e.clientY, Math.exp(-d * (e.ctrlKey ? PINCH_RATE : SCROLL_RATE)));
    }, { passive: false });
    // Safari trackpad pinch
    let g = 1;
    box.addEventListener('gesturestart', (e) => { e.preventDefault(); gesturing = true; g = 1; });
    box.addEventListener('gesturechange', (e) => { e.preventDefault(); zoomAt(e.clientX, e.clientY, e.scale / g); g = e.scale; });
    box.addEventListener('gestureend', (e) => { e.preventDefault(); gesturing = false; });

    // drag to pan (mouse, pen, one finger on the image); two fingers pinch-zoom on touch screens
    const pts = new Map();
    let panning = false, moved = false;
    box.addEventListener('pointerdown', (e) => {
      if (pts.size === 0) { panning = e.target === big; moved = false; }
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      box.setPointerCapture(e.pointerId);
      if (e.target === big) e.preventDefault();
    });
    box.addEventListener('pointermove', (e) => {
      const p = pts.get(e.pointerId);
      if (!p) return;
      if (pts.size >= 2) {
        const [a, b] = [...pts.values()];
        const d0 = Math.hypot(a.x - b.x, a.y - b.y), m0 = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
        p.x = e.clientX; p.y = e.clientY;
        const d1 = Math.hypot(a.x - b.x, a.y - b.y), m1 = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
        x += m1.x - m0.x; y += m1.y - m0.y;
        if (d0 > 0) zoomAt(m1.x, m1.y, d1 / d0); else apply();
        moved = true;
      } else if (panning) {
        x += e.clientX - p.x; y += e.clientY - p.y; p.x = e.clientX; p.y = e.clientY;
        moved = true; apply();
      }
    });
    const lift = (e) => { pts.delete(e.pointerId); if (pts.size === 0) panning = false; };
    box.addEventListener('pointerup', lift);
    box.addEventListener('pointercancel', lift);
    box.addEventListener('click', (e) => { if (e.target === box && !moved) close(); });
    box.addEventListener('dblclick', close);
  };
  document.querySelectorAll('.sl-markdown-content img:not(.no-lightbox)').forEach((img) => {
    img.addEventListener('click', (ev) => {
      if (ev.target.closest('a')) ev.preventDefault();
      open(img);
    });
  });
})();
