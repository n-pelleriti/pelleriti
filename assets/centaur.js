// Centaur portrait toggle. Styles live in site.css (.cent-*).
(() => {
  const img = document.querySelector('.portrait img');
  if (!img) return;

  const wrap = document.createElement('span');
  wrap.className = 'cent-wrap';
  wrap.tabIndex = 0;
  wrap.setAttribute('role', 'button');
  wrap.setAttribute('aria-pressed', 'false');
  wrap.setAttribute('aria-label', 'Toggle centaur');
  img.replaceWith(wrap);
  wrap.append(img);

  const leg = (x, d, i, far) =>
    `<g transform="translate(${x} 110)"${far ? ' opacity=".4"' : ''} style="--d:${d}s">
      <g class="thigh"><path class="s" style="--i:${i}" pathLength="1" d="M-4 0L5 0L4 25L0 25Z"/>
        <g transform="translate(2 24)"><g class="shin"><path class="s" style="--i:${i}" pathLength="1" d="M-2 0L2 0L1 25L3 29L-3 29L-2 25Z"/></g></g>
      </g></g>`;

  wrap.insertAdjacentHTML('beforeend', `
    <svg class="cent-frame" aria-hidden="true"><rect pathLength="1"/></svg>
    <svg class="cent-fig" viewBox="22 24 160 160" aria-hidden="true">
      <line class="ground" x1="44" y1="151.5" x2="150" y2="151.5"/>
      <rect class="qed" pathLength="1" x="155.5" y="72.1" width="9" height="9"/>
      <g transform="translate(8.6 32) scale(.72)">
        <g class="cent-body">
          ${leg(72, -0.32, 6, true)}${leg(110, -0.1, 6, true)}
          <path class="s tail" style="--i:5" pathLength="1" d="M64 94L46 104L38 128L52 108L66 101Z"/>
          <path class="s" style="--i:0" pathLength="1" d="M62 92L112 87L123 96L118 113L70 115L57 104Z"/>
          ${leg(66, -0.22, 7)}${leg(114, 0, 7)}
          <path class="s" style="--i:1" pathLength="1" d="M107 93L119 92L126 61L120 57L113 59Z"/>
          <path class="s" style="--i:2" pathLength="1" d="M118 44L124 39L130 44L128 53L121 54Z"/>
          <path class="s" style="--i:3" pathLength="1" d="M119 61L152 57L153 61L120 67Z"/>
          <path class="s limb" style="--i:4" pathLength="1" d="M146 37Q167 62 146 87Q159 62 146 37Z"/>
          <path class="s string top" style="--i:4" pathLength="1" d="M146 37L146 63"/>
          <path class="s string bot" style="--i:4" pathLength="1" d="M146 87L146 61"/>
        </g>
      </g>
      <g class="shot">
        <line class="trail" pathLength="1" x1="118" y1="76.6" x2="150" y2="76.6"/>
        <g class="arrow">
          <rect x="113.7" y="76.1" width="18" height="1"/>
          <path d="M131.5 74.4L135.5 76.6L131.5 78.8Z"/>
          <path d="M115.7 76.6L112.5 73.8L114.5 76.6L112.5 79.4Z"/>
        </g>
      </g>
      <g class="broom">
        <path class="row" d="M80 162.5H124L131 157.5H141V171H80Z"/>
        <path class="e k" style="--j:0" pathLength="1" d="M86 167L102 158.5L118 167"/>
        <path class="e" style="--j:1" pathLength="1" d="M86 167L71 160.5"/>
        <path class="e" style="--j:1" pathLength="1" d="M86 167L68 167"/>
        <path class="e" style="--j:1" pathLength="1" d="M86 167L71 173.5"/>
        <path class="e k" style="--j:2" pathLength="1" d="M118 167L133 160.5"/>
        <path class="e k" style="--j:2" pathLength="1" d="M118 167L136 167"/>
        <path class="e" style="--j:2" pathLength="1" d="M118 167L132 174"/>
        <rect class="v" style="--j:0" x="84.2" y="165.2" width="3.6" height="3.6"/>
        <rect class="v" style="--j:0" x="100.2" y="156.7" width="3.6" height="3.6"/>
        <rect class="v" style="--j:0" x="116.2" y="165.2" width="3.6" height="3.6"/>
        <rect class="v" style="--j:1" x="69.5" y="159" width="3" height="3"/>
        <rect class="v" style="--j:1" x="66.5" y="165.5" width="3" height="3"/>
        <rect class="v" style="--j:1" x="69.5" y="172" width="3" height="3"/>
        <rect class="v" style="--j:2" x="131.5" y="159" width="3" height="3"/>
        <rect class="v" style="--j:2" x="134.5" y="165.5" width="3" height="3"/>
        <rect class="v" style="--j:2" x="130.5" y="172.5" width="3" height="3"/>
      </g>
    </svg>`);

  // The frame rides on the corner brackets' centreline (.portrait::before/::after sit at -5px with a 1px border),
  // so the trace closes the brackets into a full square.
  const frame = wrap.querySelector('.cent-frame');
  const rect = frame.querySelector('rect');
  const o = 4.5;
  const fitFrame = () => {
    const w = img.offsetWidth, h = img.offsetHeight;
    frame.setAttribute('viewBox', `0 0 ${w} ${h}`);
    Object.entries({ x: -o, y: -o, width: w + 2 * o, height: h + 2 * o })
      .forEach(([k, v]) => rect.setAttribute(k, v));
  };

  // The scene finishes at ~5s; let it rest a while, then hand the frame back to the portrait.
  const HOLD_MS = 9000;
  let timer;
  const toggle = () => {
    fitFrame();
    clearTimeout(timer);
    const on = wrap.classList.toggle('on');
    wrap.setAttribute('aria-pressed', on);
    if (on) timer = setTimeout(() => { if (wrap.classList.contains('on')) toggle(); }, HOLD_MS);
  };
  wrap.addEventListener('click', toggle);
  wrap.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); }
  });
})();
