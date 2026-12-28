;(() => {
  const root = document.documentElement
  const query = (selector) => document.querySelector(selector)
  const dark = matchMedia('(prefers-color-scheme: dark)')
  const themeButton = query('#theme')
  const setTheme = (value) => {
    root.dataset.theme = value
    themeButton.setAttribute('aria-pressed', String(value === 'dark'))
  }
  setTheme(root.dataset.theme)
  themeButton.onclick = () => {
    const value = root.dataset.theme === 'dark' ? 'light' : 'dark'
    setTheme(value)
    try {
      localStorage.setItem('arktor.theme', value)
    } catch {}
  }
  dark.onchange = () => {
    try {
      if (localStorage.getItem('arktor.theme')) return
    } catch {}
    setTheme(dark.matches ? 'dark' : 'light')
  }

  const aside = query('aside')
  const toggle = query('.toc-trigger')
  function expand(open) {
    aside.classList.toggle('expanded', open)
    toggle.setAttribute('aria-expanded', String(open))
  }
  toggle.onclick = () => expand(!aside.classList.contains('expanded'))
  document.addEventListener('click', (e) => {
    if (!aside.contains(e.target) || e.target.closest('a')) expand(false)
  })
  document.addEventListener('focusin', (e) => {
    if (!aside.contains(e.target)) expand(false)
  })
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && aside.classList.contains('expanded')) {
      expand(false)
      toggle.focus()
    }
  })

  const links = [...document.querySelectorAll('.links a')]
  const headings = links.map((link) => document.getElementById(link.hash.slice(1)))
  const narrow = matchMedia('(max-width:1159px)')
  narrow.onchange = () => expand(false)
  const isArticle = root.dataset.page === 'blog'
  const references = query('#references')
  const sectionLabel = query('.toc-trigger span')
  const defaultLabel = sectionLabel.textContent
  let current
  function locate() {
    const top = parseFloat(getComputedStyle(root).scrollPaddingTop)
    let index = isArticle ? -1 : 0
    for (let i = 0; i < headings.length; i++) {
      if (headings[i].getBoundingClientRect().top > top + 10) break
      index = i
    }
    const atEnd = scrollY > 0 && scrollY + innerHeight >= root.scrollHeight - 2
    if (references && (references.getBoundingClientRect().top <= top + 10 || atEnd)) {
      index = -1
    } else if (atEnd) {
      index = headings.length - 1
    }
    if (current === index) return
    links[current]?.removeAttribute('aria-current')
    current = index
    const active = links[index]
    sectionLabel.textContent = active ? active.lastElementChild.textContent : defaultLabel
    if (!active) return
    active.setAttribute('aria-current', 'location')
    if (!narrow.matches) {
      const toc = query('#toc')
      const offset = active.getBoundingClientRect().top - toc.getBoundingClientRect().top
      if (offset < 0 || offset + active.offsetHeight > toc.clientHeight)
        toc.scrollTop += offset - toc.clientHeight / 2
    }
  }
  let frame
  function update() {
    cancelAnimationFrame(frame)
    frame = requestAnimationFrame(locate)
  }
  addEventListener('scroll', update, { passive: true })
  addEventListener('resize', update)
  addEventListener('pageshow', update)
  document.fonts.ready.then(update)
  locate()

  if (references) {
    document.addEventListener('click', (event) => {
      const link = event.target.closest('.footnote-ref a')
      if (!link || link.hash !== location.hash) return
      const item = document.getElementById(link.hash.slice(1))
      // Restart the highlight when the URL fragment hasn't changed.
      item.style.animation = 'none'
      void item.offsetWidth
      item.style.removeProperty('animation')
    })
  }

  let timeout
  const notice = query('#notice')
  for (const button of document.querySelectorAll('.copy')) {
    const code = button.closest('.codebox').querySelector('code')
    button.onclick = async () => {
      const icon = button.querySelector('use')
      try {
        await navigator.clipboard.writeText(code.textContent)
        icon.setAttribute('href', '#check')
        setTimeout(() => icon.setAttribute('href', '#copy'), 1500)
        notice.textContent = 'Copied'
      } catch {
        window.getSelection().selectAllChildren(code)
        notice.textContent = 'Code selected. Copy with Ctrl+C or ⌘C.'
      }
      notice.classList.add('on')
      clearTimeout(timeout)
      timeout = setTimeout(() => notice.classList.remove('on'), 1800)
    }
  }
})()
