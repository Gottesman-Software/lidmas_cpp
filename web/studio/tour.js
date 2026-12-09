// A guided tour: a card at the top of the side rail that walks through the page step by step.
// Each step is { title, text, run(), focus } — run() puts the page in the state the text describes,
// focus is the id of the panel to outline. The steps themselves are defined in app.js.
export function createTour({ rail, steps, onClose }) {
  const box = document.createElement('section');
  box.className = 'tour';
  box.hidden = true;
  box.setAttribute('aria-live', 'polite');
  rail.prepend(box);
  let at = -1, lit = null;
  const unlight = () => { if (lit) lit.classList.remove('tour-focus'); lit = null; };
  function show(k) {
    at = Math.min(steps.length - 1, Math.max(0, k));
    const s = steps[at];
    s.run();
    unlight();
    box.hidden = false;
    box.innerHTML = `<div class="tour-head"><small>Tour · ${at + 1} of ${steps.length}</small><button class="tour-x" aria-label="Close the tour">×</button></div>
      <h2>${s.title}</h2><p>${typeof s.text === 'function' ? s.text() : s.text}</p>
      <div class="tour-nav"><button class="tour-back" ${at ? '' : 'disabled'}>Back</button><button class="tour-next primary">${at === steps.length - 1 ? 'Finish' : 'Next'}</button></div>`;
    box.querySelector('.tour-x').onclick = close;
    box.querySelector('.tour-back').onclick = () => show(at - 1);
    box.querySelector('.tour-next').onclick = () => (at === steps.length - 1 ? close() : show(at + 1));
    lit = s.focus ? document.getElementById(s.focus) : null;
    if (lit) lit.classList.add('tour-focus');
    if (rail.scrollHeight > rail.clientHeight + 4) {
      // wide layout: the rail scrolls and the card sticks to its top; bring the outlined panel right under it
      rail.scrollTop = 0;
      if (lit) rail.scrollTop += lit.getBoundingClientRect().top - box.getBoundingClientRect().bottom - 16;
    } else if (lit) lit.scrollIntoView({ block: 'start' });   // narrow layout: the card is pinned to the bottom of the screen
    else scrollTo({ top: 0 });
  }
  function close() {
    if (at < 0) return;
    at = -1;
    unlight();
    box.hidden = true;
    if (onClose) onClose();
  }
  addEventListener('keydown', (e) => { if (e.key === 'Escape' && at >= 0 && !document.querySelector('dialog[open]')) close(); });
  return { start: (k = 0) => show(k), close, get step() { return at; } };
}
