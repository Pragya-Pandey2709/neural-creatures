// Guided tour: a step-by-step walkthrough that spotlights the real controls on
// a page. Shown once on a first visit (unless "Don't show again" was ticked),
// and replayable at any time from the "?" button in the header.
// Vanilla JS, no dependencies. Keyboard: Esc skips, ← / → go back / next,
// Tab stays inside the card. Respects prefers-reduced-motion.

const KEY = (id) => `nc-tour-${id}`;
const store = {
  // localStorage can throw (private mode, blocked storage): the tour then just
  // behaves as a first visit every time, and nothing breaks.
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
};
const reduceMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

/**
 * @param {string} id      tour name, used for the localStorage key
 * @param {Array<{target?: string, title: string, body: string}>} steps
 *   target: CSS selector of the element to spotlight (omitted, missing or
 *   hidden = a centred card with no spotlight). body: trusted HTML.
 * @param {{button?: HTMLElement, autoStart?: boolean, delay?: number}} opts
 */
export function setupTour(id, steps, { button, autoStart = true, delay = 700 } = {}) {
  let i = 0, open = false, lastFocus = null;

  const shade = el('div', 'tour-shade');
  const spot = el('div', 'tour-spot');
  const card = document.createElement('dialog');
  card.className = 'tour-card';
  card.setAttribute('aria-labelledby', 'tourTitle');
  card.setAttribute('aria-describedby', 'tourBody');
  card.innerHTML = `
    <p class="tour-count" id="tourCount"></p>
    <h2 id="tourTitle"></h2>
    <div id="tourBody" class="tour-body"></div>
    <label class="tour-never"><input type="checkbox" id="tourNever"> Don't show this tour again</label>
    <div class="tour-actions">
      <button type="button" class="ghost" id="tourSkip">Skip tour</button>
      <span class="tour-nav">
        <button type="button" id="tourBack">Back</button>
        <button type="button" class="primary" id="tourNext">Next</button>
      </span>
    </div>`;
  document.body.append(shade, spot, card);
  const q = (s) => card.querySelector(s);
  const never = q('#tourNever');

  function targetOf(step) {
    if (!step.target) return null;
    const t = document.querySelector(step.target);
    if (!t || t.closest('[hidden]') || !t.getClientRects().length) return null;
    return t;
  }

  function render() {
    const step = steps[i];
    q('#tourCount').textContent = `Step ${i + 1} of ${steps.length}`;
    q('#tourTitle').textContent = step.title;
    q('#tourBody').innerHTML = step.body;
    q('#tourBack').disabled = i === 0;
    q('#tourNext').textContent = i === steps.length - 1 ? 'Done' : 'Next';
    const t = targetOf(step);
    if (t) reveal(t, reduceMotion() ? 'auto' : 'smooth');
    place();
    // Smooth scrolling may still be settling (or not run at all in a
    // background tab): place again, and jump if the target is still off-screen.
    const shown = i;
    setTimeout(() => {
      if (!open || i !== shown) return;
      if (t) reveal(t, 'auto');
      place();
    }, reduceMotion() ? 0 : 600);
  }

  // Scroll the target into view only if it isn't already. On phones the card
  // is a bottom sheet, so the target must fit in the top half of the screen.
  function reveal(t, behavior) {
    const r = t.getBoundingClientRect();
    const sheet = innerWidth < 600, limit = sheet ? innerHeight * 0.5 : innerHeight;
    if (r.top >= 0 && r.bottom <= limit) return;
    if (sheet || r.height > innerHeight * 0.8) scrollTo({ top: scrollY + r.top - 12, behavior });
    else t.scrollIntoView({ block: 'center', inline: 'nearest', behavior });
  }

  function place() {
    if (!open) return;
    const t = targetOf(steps[i]);
    const vw = innerWidth, vh = innerHeight, pad = 8;
    card.classList.toggle('sheet', vw < 600);
    shade.hidden = false;
    if (!t) {
      spot.hidden = true;
      shade.style.clipPath = '';
      card.classList.add('centred');
      card.style.left = card.style.top = '';
      return;
    }
    card.classList.remove('centred');
    spot.hidden = false;
    const r = t.getBoundingClientRect();
    const x = Math.max(r.left - pad, 4), y = Math.max(r.top - pad, 4);
    const w = Math.min(r.right + pad, vw - 4) - x, h = Math.min(r.bottom + pad, vh - 4) - y;
    Object.assign(spot.style, { left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px` });
    // The shade dims and blocks the page except for a hole over the target, so
    // the highlighted control can be tried while the tour is open.
    shade.style.clipPath = `polygon(evenodd, 0 0, 100% 0, 100% 100%, 0 100%, 0 0, ${x}px ${y}px, ${x}px ${y + h}px, ${x + w}px ${y + h}px, ${x + w}px ${y}px, ${x}px ${y}px)`;
    if (vw < 600) { card.style.left = card.style.top = ''; return; } // phone: docked bottom sheet
    const cw = card.offsetWidth, ch = card.offsetHeight, gap = 14;
    let left, top;
    if (r.right + gap + cw < vw) { left = r.right + gap; top = r.top; }          // right of target
    else if (r.left - gap - cw > 0) { left = r.left - gap - cw; top = r.top; }   // left of target
    else if (r.bottom + gap + ch < vh) { left = r.left; top = r.bottom + gap; }  // below
    else { left = r.left; top = r.top - gap - ch; }                               // above
    left = Math.min(Math.max(left, 8), vw - cw - 8);
    top = Math.min(Math.max(top, 8), vh - ch - 8);
    card.style.left = `${left}px`;
    card.style.top = `${top}px`;
  }

  function start() {
    if (open) return;
    open = true;
    i = 0;
    never.checked = store.get(KEY(id)) === 'off';
    lastFocus = document.activeElement;
    document.documentElement.classList.add('tour-open');
    card.show();
    render();
    q('#tourNext').focus();
    addEventListener('resize', place);
    addEventListener('scroll', place, true);
    document.addEventListener('keydown', onKey, true);
  }

  function finish() {
    if (!open) return;
    open = false;
    // Ticking the box opts out of the automatic tour; a completed or skipped
    // tour without it ticked still counts as "seen" for the first-visit check.
    store.set(KEY(id), never.checked ? 'off' : 'seen');
    card.close();
    spot.hidden = shade.hidden = true;
    document.documentElement.classList.remove('tour-open');
    removeEventListener('resize', place);
    removeEventListener('scroll', place, true);
    document.removeEventListener('keydown', onKey, true);
    (button ?? lastFocus)?.focus?.();
  }

  function go(d) {
    const n = i + d;
    if (n < 0) return;
    if (n >= steps.length) { finish(); return; }
    i = n;
    render();
  }

  function onKey(e) {
    // Captured before the page's own shortcuts (Space, R, V...) so they don't fire under the tour.
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); finish(); return; }
    if (e.key === 'ArrowRight' && !e.target.matches('input')) { e.preventDefault(); e.stopPropagation(); go(1); return; }
    if (e.key === 'ArrowLeft' && !e.target.matches('input')) { e.preventDefault(); e.stopPropagation(); go(-1); return; }
    if (e.key === 'Tab') {
      const f = [...card.querySelectorAll('button:not(:disabled), input')];
      const k = f.indexOf(document.activeElement);
      if (e.shiftKey && k <= 0) { e.preventDefault(); f.at(-1).focus(); }
      else if (!e.shiftKey && k === f.length - 1) { e.preventDefault(); f[0].focus(); }
      else if (k < 0) { e.preventDefault(); f[0].focus(); }
      return;
    }
    // Other keys reach the page only from the card itself or the spotlighted control.
    const t = targetOf(steps[i]);
    if (!card.contains(e.target) && !t?.contains(e.target)) e.stopPropagation();
  }

  q('#tourNext').onclick = () => go(1);
  q('#tourBack').onclick = () => go(-1);
  q('#tourSkip').onclick = finish;
  spot.hidden = shade.hidden = true;
  if (button) button.onclick = start;
  if (autoStart && !store.get(KEY(id))) setTimeout(start, delay);
  return { start, finish };
}

function el(tag, cls) {
  const e = document.createElement(tag);
  e.className = cls;
  return e;
}
