(() => {
  const slides = [...document.querySelectorAll('[data-slide]')];
  const viewer = document.getElementById('viewer');
  const stage = document.getElementById('stage');
  const prev = document.getElementById('prev');
  const next = document.getElementById('next');
  const position = document.getElementById('position');
  const notes = document.getElementById('notes');
  const panel = document.getElementById('note-panel');
  const full = document.getElementById('full');
  let index = 0;

  function resize() {
    stage.style.setProperty('--scale', Math.min(viewer.clientWidth / 1440, viewer.clientHeight / 810));
  }

  function show(i) {
    index = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((slide, number) => {
      const active = number === index;
      slide.classList.toggle('active', active);
      slide.inert = !active;
    });
    prev.disabled = index === 0;
    next.disabled = index === slides.length - 1;
    position.textContent = `${index + 1} / ${slides.length}`;
    document.getElementById('note-text').textContent =
      slides[index].querySelector('.speaker-note').content.textContent;
  }

  function fromHash() {
    const target = slides.findIndex(slide => `#${slide.id}` === location.hash);
    show(target < 0 ? 0 : target);
  }

  function go(i) {
    if (i < 0 || i >= slides.length || index === i) return;
    location.hash = slides[i].id;
  }

  function toggleNotes() {
    panel.hidden = !panel.hidden;
    notes.setAttribute('aria-expanded', String(!panel.hidden));
  }

  async function toggleFull() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      full.title = 'Trình duyệt không cho bật toàn màn hình trực tiếp.';
    }
  }

  document.documentElement.classList.add('js');
  prev.addEventListener('click', () => go(index - 1));
  next.addEventListener('click', () => go(index + 1));
  notes.addEventListener('click', toggleNotes);
  full.addEventListener('click', toggleFull);
  window.addEventListener('hashchange', fromHash);
  window.addEventListener('resize', resize);
  document.addEventListener('fullscreenchange', () => {
    full.textContent = document.fullscreenElement ? 'Thoát toàn màn hình' : 'Toàn màn hình';
    resize();
  });
  document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || (event.target instanceof Element && event.target.matches('input, textarea, select'))) return;
    if (event.key === ' ' && event.target instanceof Element && event.target.closest('button, a')) return;
    const commands = {
      ArrowRight: () => go(index + 1), PageDown: () => go(index + 1), ' ': () => go(index + 1),
      ArrowLeft: () => go(index - 1), PageUp: () => go(index - 1),
      Home: () => go(0), End: () => go(slides.length - 1),
      n: toggleNotes, f: toggleFull,
    };
    if (commands[event.key]) {
      event.preventDefault();
      commands[event.key]();
    }
  });
  resize();
  fromHash();
})();
