// Keyboard & button navigation for slide decks
(function () {
  const TOTAL = 46;

  function currentSlide() {
    const m = location.pathname.match(/slide-(\d+)\.html/);
    return m ? parseInt(m[1], 10) : 1;
  }

  function goTo(n) {
    if (n < 1 || n > TOTAL) return;
    const pad = String(n).padStart(2, '0');
    location.href = `slide-${pad}.html`;
  }

  document.addEventListener('keydown', function (e) {
    const cur = currentSlide();
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'ArrowDown')  { e.preventDefault(); goTo(cur + 1); }
    if (e.key === 'ArrowLeft'  || e.key === 'ArrowUp')   { e.preventDefault(); goTo(cur - 1); }
    if (e.key === 'Home')  { e.preventDefault(); goTo(1); }
    if (e.key === 'End')   { e.preventDefault(); goTo(TOTAL); }
  });

  // Scale slide to viewport
  function scaleSlide() {
    const slide = document.querySelector('.slide');
    if (!slide) return;
    const scaleW = window.innerWidth  / 1280;
    const scaleH = window.innerHeight / 720;
    const scale  = Math.min(scaleW, scaleH);
    slide.style.transform = `scale(${scale})`;
    slide.style.marginLeft = `${(window.innerWidth  - 1280 * scale) / 2}px`;
    slide.style.marginTop  = `${(window.innerHeight - 720  * scale) / 2}px`;
  }

  window.addEventListener('resize', scaleSlide);
  document.addEventListener('DOMContentLoaded', function () {
    scaleSlide();
    // Update progress bar
    const cur = currentSlide();
    const bar = document.querySelector('.progress');
    if (bar) bar.style.width = `${(cur / TOTAL) * 100}%`;
    // Disable prev/next buttons at edges
    const prev = document.getElementById('btn-prev');
    const next = document.getElementById('btn-next');
    if (prev && cur === 1)     prev.classList.add('disabled');
    if (next && cur === TOTAL) next.classList.add('disabled');
    // Set counter
    const counter = document.querySelector('.nav-counter');
    if (counter) counter.textContent = `${cur} / ${TOTAL}`;

    // Init highlight.js
    if (window.hljs) {
      document.querySelectorAll('pre code').forEach(function (el) {
        hljs.highlightElement(el);
      });
    }
  });

  // Expose goTo globally for buttons
  window.goTo = goTo;
  window.currentSlide = currentSlide;
})();
