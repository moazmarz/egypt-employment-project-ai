const { chromium } = require('playwright');
const DIR = process.argv[2] || 'video_tmp';  // usage: node scripts/record_demo.js [out dir]  (demo_app.py must be running)
(async () => {
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 1280, height: 720 }, recordVideo: { dir: DIR, size: { width: 1280, height: 720 } } });
  const p = await ctx.newPage();
  await p.goto('http://127.0.0.1:7860/');
  await p.waitForSelector('text=Submit');
  // overlay: fake cursor, caption bar, title card
  await p.addStyleTag({ content: `
    #cur{position:fixed;z-index:99999;width:22px;height:22px;border-radius:50%;background:rgba(200,85,61,.85);border:2px solid #fff;
         box-shadow:0 0 6px rgba(0,0,0,.4);pointer-events:none;transform:translate(-50%,-50%);transition:width .1s,height .1s;left:1200px;top:640px}
    #cur.down{width:14px;height:14px}
    #cap{position:fixed;z-index:99998;left:0;right:0;bottom:0;padding:14px 40px 16px;background:rgba(11,79,108,.94);color:#fff;
         font:600 21px/1.35 Calibri,Arial,sans-serif;text-align:center;transition:opacity .3s;min-height:30px}
    #cap small{display:block;font-weight:400;font-size:16px;color:#cfe3ec;margin-top:3px}
    #card{position:fixed;z-index:99997;inset:0;background:#0B4F6C;color:#fff;display:flex;flex-direction:column;justify-content:center;
          padding:0 90px;font-family:Cambria,Georgia,serif;transition:opacity .6s}
    #card .k{font:700 17px Calibri,Arial;letter-spacing:3px;color:#E9A23B;margin-bottom:14px}
    #card .t{font-size:56px;font-weight:700;margin-bottom:12px}
    #card .s{font-size:25px;color:#DCE8EE;margin-bottom:34px}
    #card .n{font:20px Calibri,Arial;color:#fff}
    .hl{outline:4px solid #E9A23B !important;outline-offset:2px;background:#FFF6E5 !important;font-weight:700 !important}` });
  await p.evaluate(() => {
    const c = document.createElement('div'); c.id = 'cur'; document.body.appendChild(c);
    document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    document.addEventListener('mousedown', () => c.classList.add('down'), true);
    document.addEventListener('mouseup', () => c.classList.remove('down'), true);
    const cap = document.createElement('div'); cap.id = 'cap'; cap.style.opacity = 0; document.body.appendChild(cap);
  });
  let mx = 1200, my = 640; await p.mouse.move(1200, 640);
  const W = ms => p.waitForTimeout(ms);
  const caption = async (t, sub) => p.evaluate(([t, sub]) => { const c = document.getElementById('cap');
      c.innerHTML = t + (sub ? `<small>${sub}</small>` : ''); c.style.opacity = t ? 1 : 0; }, [t, sub || '']);
  const moveTo = async loc => { const bb = await loc.boundingBox(); const x = bb.x + bb.width / 2, y = bb.y + bb.height / 2;
      await p.mouse.move(x, y, { steps: 18 }); mx = x; my = y; await W(150); };
  const click = async loc => { await moveTo(loc); await p.mouse.down(); await W(90); await p.mouse.up(); await W(350); };
  const radio = async v => click(p.locator(`label:has(input[type=radio][value="${v}"])`));
  const choose = async (label, v) => { await click(p.getByRole('combobox', { name: label })); await W(400);
      await click(p.getByRole('option', { name: v, exact: true })); await W(300); };
  const age = async v => { const inp = p.getByLabel('number input for Age'); await click(inp);
      await p.keyboard.press('Control+A'); await p.keyboard.type(String(v), { delay: 120 }); await p.keyboard.press('Tab'); await W(400); };
  const out = p.locator('textarea').first();
  const prob = p.getByLabel('P(employed)');
  const submit = async () => { const before = await prob.inputValue(); await click(p.getByRole('button', { name: 'Submit' }));
      await p.waitForFunction(([b]) => { const n = document.querySelector('input[aria-label="P(employed)"]'); return n && n.value !== b; }, [before], { timeout: 15000 }).catch(() => {});
      await W(500);
      await p.evaluate(() => document.querySelectorAll('textarea, input[aria-label="P(employed)"]').forEach(e => e.classList.add('hl')));
      const r = [await out.inputValue(), await prob.inputValue()]; console.log('result', r.join(' ')); return r; };
  const unhl = () => p.evaluate(() => document.querySelectorAll('.hl').forEach(e => e.classList.remove('hl')));

  // title card
  await p.evaluate(() => { const d = document.createElement('div'); d.id = 'card'; d.innerHTML =
    `<div class="k">COURSE PROJECT D.8 · LIVE DEMO</div><div class="t">Who Is Employed?</div>
     <div class="s">Employment status in Egypt (Afrobarometer 2015): the final random-forest model in a Gradio app</div>
     <div class="n">Moaz Mohamed · Abdullah Monzer · Mohamed Hossam<br><span style="color:#BFD3DC;font-size:17px">Artificial Intelligence (EED470 &amp; CSA 311) · Dr. Nermin Salem</span></div>`;
    document.body.appendChild(d); });
  await W(5500);
  await p.evaluate(() => { const d = document.getElementById('card'); d.style.opacity = 0; setTimeout(() => d.remove(), 700); });
  await W(900);

  await caption('Educational demo: it classifies the employment status recorded in a 2015 survey.', 'It is not a tool for decisions about real people. All answers we do not set are filled with typical (median) values.');
  await moveTo(p.getByText('Educational demo only')); await W(4500);

  // 1 man 30 secondary urban lower egypt
  await caption('1 · A man, 30, secondary education, urban Lower Egypt', 'These are the default inputs. Press Submit.');
  await moveTo(p.getByText('Gender', { exact: true })); await W(1800);
  let r = await submit();
  await caption(`1 · Man, 30, secondary → ${r[0]}, P = ${r[1]}`, 'For men, the model is almost certain.'); await W(4200); await unhl();

  // 2 same, woman
  await caption('2 · Same person: we change ONLY the gender', 'Everything else stays the same.');
  await radio('Female'); await W(800); r = await submit();
  await caption(`2 · Same person as a woman → ${r[0]}, P = ${r[1]}`, 'Only the gender changed, and the probability drops from 0.98 to 0.34.'); await W(5500); await unhl();

  // 3 woman university
  await caption('3 · Same woman, now with a completed university degree');
  await choose('Education', 'University completed'); r = await submit();
  await caption(`3 · Woman with a university degree → ${r[0]}, P = ${r[1]}`, 'Even with a degree she stays below 0.5: for women the model needs very strong evidence.'); await W(5500); await unhl();

  // 4 man 19
  await caption('4 · Back to a man with secondary education, now aged 19');
  await radio('Male'); await choose('Education', 'Secondary completed'); await age(19); r = await submit();
  await caption(`4 · Man, 19 → ${r[0]}, P = ${r[1]}`, 'Younger men are less certain (many are students or job-seekers).'); await W(4800); await unhl();

  // 5 man 65
  await caption('5 · The same man at 65');
  await age(65); r = await submit();
  await caption(`5 · Man, 65 → ${r[0]}, P = ${r[1]}`, 'For men, only age changes the answer: very young or retirement age.'); await W(4800); await unhl();

  // 6 woman 40 no schooling rural upper egypt
  await caption('6 · A woman, 40, no formal schooling, rural Upper Egypt');
  await radio('Female'); await age(40); await choose('Education', 'No formal schooling'); await choose('Region', 'Upper Egypt'); await radio('Rural');
  r = await submit();
  await caption(`6 · Woman, 40, no schooling, rural Upper Egypt → ${r[0]}, P = ${r[1]}`, 'The lowest probability of all: on the test set, every employed woman with primary schooling or less was missed.'); await W(5500); await unhl();

  // closing
  await caption('Overall: accuracy 0.79, ROC-AUC 0.88 on unseen data, but recall 0.99 for men and only 0.40 for women.',
                'That is why we audited the model for fairness and tested two mitigations (slides 10–11).');
  await p.mouse.move(1180, 640, { steps: 15 }); await W(6500);
  await p.evaluate(() => { const d = document.createElement('div'); d.id = 'card'; d.style.opacity = 0; d.innerHTML =
    `<div class="k">DEMO SUMMARY</div><div class="t" style="font-size:44px">Accurate is not the same as fair</div>
     <div class="s">Man 0.98 → same person as a woman 0.34 · woman with a degree 0.46 · man 19: 0.63 · man 65: 0.45</div>
     <div class="n">Educational use only · Afrobarometer R6 Egypt 2015 (ICPSR 36682)</div>`;
    document.body.appendChild(d); requestAnimationFrame(() => d.style.opacity = 1); });
  await W(5000);
  await ctx.close(); await b.close();
})();
