(() => {
  const stage = document.getElementById('stage');
  const slides = [...document.querySelectorAll('.slide')];
  const prog = document.getElementById('progress');
  const counter = document.getElementById('counter');
  const notesBox = document.getElementById('notes');
  const notesText = document.getElementById('notes-text');
  const notesTitle = document.getElementById('notes-title');
  const lb = document.getElementById('lightbox');
  const ALL = /[?&]all/.test(location.search);   // ?all: chế độ in PDF, không bật ghi chú
  const NOTES_KEY = 'dut-deck-notes';
  let cur = 0;

  // đánh số trang ở chân slide
  slides.forEach((s, i) => s.querySelectorAll('.pg').forEach(p => p.textContent = String(i + 1).padStart(2, '0')));

  if (!ALL && localStorage.getItem(NOTES_KEY) === '1') document.body.classList.add('notes-on');

  function fit() {
    const np = document.body.classList.contains('notes-on') ? notesBox.offsetWidth : 0;
    const s = Math.min((innerWidth - np) / 1600, innerHeight / 900);
    stage.style.transform = `translate(-50%,-50%) scale(${s})`;
  }
  addEventListener('resize', fit); fit();

  function show(i) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, k) => s.classList.toggle('active', k === i));
    cur = i;
    prog.style.width = `calc((100vw - var(--np)) * ${(i + 1) / slides.length})`;
    counter.textContent = `${i + 1} / ${slides.length}`;
    const n = slides[i].querySelector('.notes');
    notesText.innerHTML = n ? n.innerHTML : '';
    notesTitle.textContent = `${i + 1}. ` + (slides[i].dataset.title || slides[i].querySelector('h1,h2')?.textContent || '');
    notesBox.scrollTop = 0;
    history.replaceState(null, '', '#' + (i + 1));
  }

  const next = () => show(cur + 1);
  const prev = () => show(cur - 1);
  function toggleNotes() {
    const on = document.body.classList.toggle('notes-on');
    localStorage.setItem(NOTES_KEY, on ? '1' : '0');
    setTimeout(fit, 320);
  }

  addEventListener('keydown', e => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    if (lb.classList.contains('show')) { if (['Escape', ' ', 'Enter'].includes(e.key)) lb.classList.remove('show'); return; }
    if (['ArrowRight', 'PageDown', ' ', 'Enter'].includes(e.key)) { e.preventDefault(); next(); }
    else if (['ArrowLeft', 'PageUp', 'Backspace'].includes(e.key)) { e.preventDefault(); prev(); }
    else if (e.key === 'Home') show(0);
    else if (e.key === 'End') show(slides.length - 1);
    else if (e.key === 'f' || e.key === 'F') { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => {}); }
    else if (e.key === 'n' || e.key === 'N') toggleNotes();
  });

  document.addEventListener('click', e => {
    if (e.target.matches('.fig img')) { lb.querySelector('img').src = e.target.src; lb.classList.add('show'); return; }
    if (e.target.closest('#lightbox')) { lb.classList.remove('show'); return; }
    if (e.target.closest('#notes')) return;
    const a = e.target.closest('a[href^="#"]');
    if (a) { e.preventDefault(); const k = slides.findIndex(s => s.id === a.getAttribute('href').slice(1)); if (k >= 0) show(k); return; }
    if (e.target.closest('a')) return;
    (e.clientX < innerWidth * 0.25 ? prev : next)();
  });

  let tx = null;
  addEventListener('touchstart', e => tx = e.touches[0].clientX, { passive: true });
  addEventListener('touchend', e => { if (tx === null) return; const d = e.changedTouches[0].clientX - tx; if (Math.abs(d) > 50) (d < 0 ? next : prev)(); tx = null; });

  setTimeout(() => document.getElementById('hint').style.opacity = 0, 6000);
  const start = parseInt(location.hash.slice(1)) - 1;
  show(isNaN(start) ? 0 : start);
})();
