const assert = require('node:assert/strict')
const { spawn } = require('node:child_process')
const { once } = require('node:events')
const path = require('node:path')
const { chromium } = require(process.env.APERTURE_PLAYWRIGHT_PATH || 'playwright')
const base = 'http://127.0.0.1:' + (process.env.APERTURE_BROWSER_PORT || '8797')

async function fixtureAction(action) {
  const bootstrap = await fetch(base + '/api/bootstrap', { signal: AbortSignal.timeout(2000) })
  const { token } = await bootstrap.json()
  const response = await fetch(base + '/api/_smoke/' + action, {
    method: 'POST', headers: { Origin: base, 'X-Aperture-Token': token },
    signal: AbortSignal.timeout(2000),
  })
  assert.ok(response.ok)
}

async function verify() {
  const root = path.resolve(__dirname, '..')
  const server = spawn(process.env.APERTURE_PYTHON || '.venv/Scripts/python.exe',
    ['-B', 'tools/web_smoke_fixture.py'], { cwd: root, stdio: ['ignore', 'inherit', 'inherit'], windowsHide: true })
  const finished = once(server, 'close')
  let browser, page
  const requests = []
  const errors = []
  try {
    for (let attempt = 0; ; attempt++) {
      try { if ((await fetch(base + '/api/bootstrap')).ok) break } catch {}
      if (attempt === 100 || server.exitCode !== null) throw new Error('Fixture server did not start')
      await new Promise(resolve => setTimeout(resolve, 100))
    }
    const edge = process.env.APERTURE_EDGE_PATH ? { executablePath: process.env.APERTURE_EDGE_PATH } : { channel: 'msedge' }
    browser = await chromium.launch({ ...edge, headless: true })
    page = await browser.newPage()
    page.setDefaultTimeout(12000)
    page.on('request', request => {
      if (request.method() === 'POST' && request.url() === base + '/api/runs') requests.push(request.postDataJSON())
    })
    page.on('pageerror', error => errors.push(error.message))
    page.on('response', response => {
      if (response.status() >= 400 && response.url().startsWith(base + '/api/')) {
        errors.push(response.status() + ' ' + response.url())
      }
    })
    await page.goto(base + '/#/conversations?new=1')
    const composer = page.getByRole('textbox', { name: 'Message APERTURE' })
    const newChat = page.getByRole('button', { name: 'New conversation' })
    async function send(message, reply) {
      await composer.fill(message)
      await composer.press('Enter')
      await page.getByText(reply, { exact: true }).waitFor()
      await page.waitForURL(/session=.+&turn=/)
    }
    await page.getByRole('button', { name: 'Write draft' }).click()
    await send('draft-one', 'Fixture draft draft-one')
    const first = page.url()
    const sourceQuery = new URL(first).hash.split('?')[1]
    const source = new URLSearchParams(sourceQuery)
    await page.reload()
    await composer.fill('chat-two')
    await composer.press('Enter')
    const processing = page.locator('.live-activity').getByText('Processing', { exact: true })
    await processing.waitFor()
    await page.reload()
    await processing.waitFor()
    await fixtureAction('release-turn')
    await page.getByText('Fixture chat chat-two', { exact: true }).waitFor()
    await page.waitForURL(url => url.href !== first && url.hash.includes('&turn='))
    assert.ok(requests[1].session_id)
    assert.equal(new URLSearchParams(new URL(page.url()).hash.split('?')[1]).get('session'), source.get('session'))

    await newChat.click()
    await page.reload()
    await composer.waitFor()
    assert.match(page.url(), /new=1$/)
    await send('evict-first', 'Fixture chat evict-first')
    await page.goto(first)
    await page.getByRole('button', { name: 'Continue from this turn' }).click()
    await send('branch-reply', 'Fixture chat branch-reply with draft-one, Fixture draft draft-one')
    assert.deepEqual(requests[3].source, { episode_id: source.get('session'), turn_id: source.get('turn') })
    assert.equal(requests[3].session_id, undefined)
    assert.equal(await page.getByRole('link', { name: 'Open source turn' }).getAttribute('href'), new URL(first).hash)
    await page.goto(base + '/#/goals')
    await page.getByRole('link', { name: /Prepare the next Atlas/ }).click()
    const resume = page.getByRole('button', { name: 'Resume goal', exact: true })
    const dialog = page.getByRole('dialog', { name: 'Resume this goal?' })
    const instruction = dialog.getByRole('textbox', { name: /Resume instruction/ })
    await resume.click()
    assert.equal(await instruction.inputValue(), 'Check for missing references.')
    await dialog.getByRole('button', { name: 'Cancel', exact: true }).click()
    assert.equal(requests.length, 4)
    await resume.click()
    await instruction.fill('Check two links.')
    await dialog.getByRole('button', { name: 'Start execution' }).click()
    await page.getByText('Fixture chat /goal resume Check two links.', { exact: true }).waitFor()
    assert.equal(requests[4].goal_action, 'resume')
    assert.equal(requests[4].message, 'Check two links.')

    await page.goto(base + '/#/approvals')
    const original = 'Review Atlas field notes on Friday afternoons.'
    const edited = 'Review Atlas field notes on Friday afternoons starting next week.'
    await page.getByRole('link', { name: new RegExp(original) }).click()
    await page.getByRole('button', { name: 'Edit and approve' }).click()
    const review = page.getByRole('dialog', { name: 'Edit and approve this proposal?' })
    const wording = review.getByRole('textbox', { name: 'Approved wording' })
    assert.equal(await wording.inputValue(), original)
    await wording.fill(edited)
    await review.getByRole('button', { name: 'Approve proposal' }).click()
    await page.getByText('Memory proposal approved.', { exact: true }).waitFor()
    await page.getByText(original, { exact: true }).waitFor()
    await page.getByRole('link', { name: edited, exact: true }).waitFor()
    assert.deepEqual(errors, [])
    console.log('Draft handoff, live reload, fresh conversation, recorded branch, goal resume and memory edit approval passed.')
  } catch (error) {
    if (page) console.error({ url: page.url(), requests, errors, body: (await page.locator('body').innerText()).slice(-2000) })
    throw error
  } finally {
    if (browser) await browser.close()
    if (server.exitCode === null) {
      const timeout = setTimeout(() => server.kill(), 8000)
      try {
        await fixtureAction('shutdown')
      } catch {
        server.kill()
      } finally {
        await finished
        clearTimeout(timeout)
      }
    }
  }
}

verify().catch(error => { console.error(error); process.exitCode = 1 })
