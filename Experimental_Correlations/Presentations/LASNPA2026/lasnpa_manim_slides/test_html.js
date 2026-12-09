const { chromium } = require('playwright');
(async () => {
  const f = process.argv[2], shots = process.argv[3];
  const browser = await chromium.launch({ args: ['--autoplay-policy=no-user-gesture-required'] });
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 }, offline: true });
  const page = await ctx.newPage();
  const errors = [], requests = [];
  page.on('pageerror', e => errors.push(String(e)));
  page.on('request', r => { if (!r.url().startsWith('data:') && !r.url().startsWith('file:')) requests.push(r.url()); });
  await page.goto('file://' + f);
  await page.waitForFunction(() => window.Reveal && Reveal.isReady && Reveal.isReady(), null, { timeout: 30000 });
  const total = await page.evaluate(() => Reveal.getTotalSlides());
  const nvid = await page.evaluate(() => document.querySelectorAll('section[data-background-video]').length);
  console.log('reveal ready; slides:', total, ' video backgrounds:', nvid);
  const targets = [0, 6, 8, 20, 27, total - 1];
  for (const k of targets) {
    await page.evaluate(k => Reveal.slide(k), k);
    await page.waitForTimeout(2500);
    const st = await page.evaluate(() => { const v = document.querySelector('.slide-background.present video');
      return v ? { t: +v.currentTime.toFixed(2), paused: v.paused, w: v.videoWidth } : null; });
    console.log('slide', k, 'video', JSON.stringify(st));
    await page.screenshot({ path: `${shots}/h${String(k).padStart(2, '0')}.png` });
  }
  await page.keyboard.press('ArrowRight'); await page.waitForTimeout(300);
  console.log('after ArrowRight index:', JSON.stringify(await page.evaluate(() => Reveal.getIndices())));
  console.log('page errors:', errors.length ? errors : 'none', '| network requests:', requests.length ? requests : 'none');
  await browser.close();
})();
