/* ==========================================================================
   RepoSage — Application logic
   ========================================================================== */
(function () {
  'use strict';

  /* ---------- State ---------- */
  let langChartInstance = null;
  let chatHistory = [];
  let isAsking = false;
  let ingestInProgress = false;
  let currentMode = 'ask';

  const MODE_LABEL = { ask: 'ask', explain: 'explain', docs: 'document' };

  /* ---------- DOM ---------- */
  const $ = (id) => document.getElementById(id);

  const els = {
    repoUrl: $('repoUrl'),
    urlStatus: $('urlStatus'),
    ingestBtn: $('ingestBtn'),
    ingestStatus: $('ingestStatus'),
    dashboard: $('dashboard'),
    statFiles: $('statFiles'),
    statChunks: $('statChunks'),
    statLoc: $('statLoc'),
    statKeywords: $('statKeywords'),
    repoInfo: $('repoInfo'),
    readmeSummary: $('readmeSummary'),
    fileTable: $('fileTable'),
    langChart: $('langChart'),
    chatBox: $('chatBox'),
    question: $('question'),
    askBtn: $('askBtn'),
    askStatus: $('askStatus'),
    exportBtn: $('exportBtn'),
    clearBtn: $('clearBtn'),
    themeToggle: $('themeToggle'),
    toastContainer: $('toastContainer')
  };

  /* ---------- Theme ---------- */
  const THEME_KEY = 'repoSage-theme';

  function getPreferredTheme() {
    const stored = localStorage.getItem(THEME_KEY);
    if (stored) return stored;
    return (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light';
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(THEME_KEY, theme);
    if (els.themeToggle) {
      els.themeToggle.setAttribute('aria-pressed', theme === 'dark' ? 'true' : 'false');
      els.themeToggle.setAttribute('aria-label', theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode');
      els.themeToggle.innerHTML = theme === 'dark'
        ? '<i class="bi bi-sun"></i>'
        : '<i class="bi bi-moon-stars"></i>';
    }
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute('data-theme') || 'light';
    applyTheme(current === 'dark' ? 'light' : 'dark');
  }

  /* ---------- Toasts ---------- */
  function showToast(message, type = 'info', duration = 4200) {
    if (!els.toastContainer) return;
    const icons = { success: 'bi-check-circle', error: 'bi-x-circle', info: 'bi-info-circle' };
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.setAttribute('role', 'status');
    toast.innerHTML = `<i class="bi ${icons[type] || icons.info}"></i><span>${escapeHtml(message)}</span>`;
    els.toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.classList.add('toast-exit');
      setTimeout(() => toast.remove(), 240);
    }, duration);
  }

  /* ---------- URL validation ---------- */
  function validateGitHubUrl(url) {
    try {
      const u = new URL(url);
      return u.hostname === 'github.com' && u.pathname.split('/').filter(Boolean).length >= 2;
    } catch (e) {
      return false;
    }
  }

  function debounce(fn, ms) {
    let t;
    return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
  }

  function updateUrlStatus() {
    const url = els.repoUrl.value.trim();
    if (!url) {
      els.urlStatus.textContent = '';
      els.urlStatus.classList.remove('visible');
      return;
    }
    const valid = validateGitHubUrl(url);
    els.urlStatus.innerHTML = valid
      ? '<i class="bi bi-check-circle" style="color:var(--success)"></i>'
      : '<i class="bi bi-exclamation-circle" style="color:var(--danger)"></i>';
    els.urlStatus.classList.add('visible');
  }

  /* ---------- Ingest ---------- */
  function setAndIngest(url) {
    els.repoUrl.value = url;
    updateUrlStatus();
    ingest();
  }

  function showDashboardSkeleton() {
    els.dashboard.classList.add('visible');
    els.statFiles.textContent = '–';
    els.statChunks.textContent = '–';
    els.statLoc.textContent = '–';
    els.statKeywords.innerHTML = '<span class="skeleton skeleton-text short"></span>';
    els.repoInfo.innerHTML = '<div class="skeleton skeleton-text short"></div><div class="skeleton skeleton-text"></div>';
    els.readmeSummary.innerHTML = '<div class="skeleton skeleton-text"></div><div class="skeleton skeleton-text short"></div><div class="skeleton skeleton-text"></div>';
    els.fileTable.innerHTML = '<div class="skeleton skeleton-text"></div><div class="skeleton skeleton-text"></div><div class="skeleton skeleton-text"></div>';
  }

  async function ingest() {
    if (ingestInProgress) return;
    const url = els.repoUrl.value.trim();
    if (!url) { showToast('Enter a repository URL.', 'error'); return; }
    if (!validateGitHubUrl(url)) { showToast('That doesn\'t look like a GitHub repository URL.', 'error'); return; }

    ingestInProgress = true;
    els.ingestBtn.disabled = true;
    els.ingestStatus.innerHTML = '<span class="spinner-border spinner-border-sm"></span> Opening repository…';
    showDashboardSkeleton();

    try {
      const res = await fetch('/ingest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not open repository');

      els.ingestStatus.innerHTML = '';
      renderDashboard(data);
      showToast(`${data.repo} is ready.`, 'success');
      history.replaceState(null, '', '/?repo=' + encodeURIComponent(url));
    } catch (e) {
      els.ingestStatus.innerHTML = '';
      showToast('Unable to load that repository. ' + e.message, 'error');
      els.dashboard.classList.remove('visible');
    } finally {
      ingestInProgress = false;
      els.ingestBtn.disabled = false;
    }
  }

  /* ---------- Dashboard ---------- */
  function renderDashboard(data) {
    els.dashboard.classList.add('visible');

    els.statFiles.textContent = data.files;
    els.statChunks.textContent = data.chunks;
    els.statLoc.textContent = (data.stats.total_loc || 0).toLocaleString();

    const keywords = data.stats.top_keywords || [];
    els.statKeywords.innerHTML = keywords.length
      ? keywords.map(k => `<span class="keyword-tag">${escapeHtml(k)}</span>`).join('')
      : '<span class="text-quaternary">–</span>';

    els.repoInfo.innerHTML = `
      <div class="repo-name">${escapeHtml(data.repo)}</div>
      <a class="repo-url" href="${escapeHtml(data.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(data.url)}</a>
    `;

    els.readmeSummary.innerHTML = data.summary
      ? data.summary.split('\n').filter(l => l.trim()).map(l => `<div>${escapeHtml(l)}</div>`).join('')
      : '<span>No summary available.</span>';

    const rows = (data.stats.file_rows || []).slice(0, 8);
    if (rows.length) {
      let html = '<table class="file-table"><thead><tr><th>File</th><th style="text-align:right">Lines</th><th style="text-align:right">Fn/Cls</th></tr></thead><tbody>';
      rows.forEach(r => {
        html += `<tr>
          <td class="file-name" title="${escapeHtml(r.source)}">${escapeHtml(r.source)}</td>
          <td class="file-meta">${r.loc}</td>
          <td class="file-meta">${r.funcs}/${r.classes}</td>
        </tr>`;
      });
      html += '</tbody></table>';
      els.fileTable.innerHTML = html;
    } else {
      els.fileTable.innerHTML = '<span style="color:var(--text-quaternary);font-size:.85rem">No file data.</span>';
    }

    renderLangChart(data.stats.lang_counter || {});
  }

  function renderLangChart(langCounter) {
    const ctx = els.langChart;
    if (!ctx || typeof Chart === 'undefined') return;

    const labels = Object.keys(langCounter);
    const vals = Object.values(langCounter);
    if (langChartInstance) langChartInstance.destroy();

    if (!labels.length) {
      ctx.parentElement.innerHTML = '<div style="height:100%;display:flex;align-items:center;justify-content:center;color:var(--text-quaternary);font-size:.85rem">No language data</div>';
      return;
    }

    langChartInstance = new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels,
        datasets: [{
          data: vals,
          backgroundColor: ['#2563eb', '#7c3aed', '#0891b2', '#059669', '#d97706', '#dc2626', '#64748b', '#db2777'],
          borderWidth: 0,
          hoverOffset: 4
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '68%',
        plugins: {
          legend: {
            position: 'right',
            align: 'center',
            labels: {
              boxWidth: 10, boxHeight: 10, useBorderRadius: true, borderRadius: 3,
              padding: 10, font: { size: 11 }, color: getComputedStyle(document.documentElement).getPropertyValue('--text-tertiary').trim() || '#64748b'
            }
          }
        }
      }
    });
  }

  /* ---------- Chat rendering ---------- */
  function addUserMessage(text, modeKey) {
    const msg = document.createElement('div');
    msg.className = 'msg user';
    msg.innerHTML = `<div class="bubble user">${escapeHtml(text)}<span class="msg-mode">${escapeHtml(MODE_LABEL[modeKey] || modeKey)}</span></div>`;
    els.chatBox.appendChild(msg);
  }

  function addBotMessage(html) {
    const msg = document.createElement('div');
    msg.className = 'msg bot';
    msg.innerHTML = `<div class="bubble bot">${html}</div>`;
    els.chatBox.appendChild(msg);
    scrollChatToBottom();
  }

  function addSources(container, sources) {
    if (!sources || !sources.length) return;
    let html = '<div class="sources"><div class="sources-label"><i class="bi bi-link-45deg"></i> Sources</div>';
    sources.forEach(s => {
      const code = /\.(py|pyw|c|h|cpp|hpp|cc|cxx|hh|java|kt|go|rs|cs|swift|scala|js|jsx|ts|tsx|rb|php|sh|html|css|sql)$/.test(s.source);
      const body = escapeHtml(s.content.slice(0, 380));
      html += `<div class="source-item">
        <div class="source-badge">${escapeHtml(s.source)}</div>
        ${code ? `<pre><code>${body}</code></pre>` : `<div class="source-body">${body}${s.content.length > 380 ? '…' : ''}</div>`}
      </div>`;
    });
    html += '</div>';
    container.insertAdjacentHTML('beforeend', html);
  }

  function showTypingIndicator() {
    const msg = document.createElement('div');
    msg.id = 'typingIndicator';
    msg.className = 'msg bot';
    msg.innerHTML = `<div class="bubble bot"><div class="typing"><span class="typing-dots"><span></span><span></span><span></span></span><span class="typing-label">Thinking…</span></div></div>`;
    els.chatBox.appendChild(msg);
    scrollChatToBottom();
  }

  function hideTypingIndicator() {
    const ind = $('typingIndicator');
    if (ind) ind.remove();
  }

  function scrollChatToBottom() { els.chatBox.scrollTop = els.chatBox.scrollHeight; }

  async function ask() {
    const q = els.question.value.trim();
    if (!q || isAsking) return;

    addUserMessage(q, currentMode);
    els.question.value = '';
    isAsking = true;
    els.askBtn.disabled = true;
    if (els.askStatus) els.askStatus.textContent = '';
    showTypingIndicator();

    try {
      const res = await fetch('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, mode: currentMode })
      });

      let data = null;
      try {
        data = await res.json();
      } catch (parseErr) {
        // Non-JSON response (e.g. a proxy/webserver error page). Map to something friendly.
        throw friendError('The service returned an unexpected response. Please try again in a moment.');
      }

      hideTypingIndicator();

      if (!res.ok) throw friendError(friendlyMessage(res, data));

      const ansHtml = (typeof marked !== 'undefined') ? marked.parse(data.answer) : escapeHtml(data.answer);
      const lastMsg = els.chatBox.querySelector('.msg.bot:last-of-type .bubble.bot') || els.chatBox.lastElementChild?.querySelector('.bubble.bot');
      addBotMessage(ansHtml);
      addSources(els.chatBox.lastElementChild.querySelector('.bubble.bot'), data.sources);
      injectCopyButtons();

      if (typeof hljs !== 'undefined') {
        setTimeout(() => {
          els.chatBox.querySelectorAll('pre code').forEach(el => {
            try { hljs.highlightElement(el); } catch (e) { /* ignore */ }
          });
        }, 30);
      }

      chatHistory.push({ q, mode: currentMode, answer: data.answer, sources: data.sources || [] });
    } catch (e) {
      hideTypingIndicator();
      let errMsg;
      if (e && e.friendly) {
        errMsg = e.message;
      } else {
        // Network error or unexpected failure — keep it generic.
        errMsg = 'Could not reach the service. Please try again in a moment.';
      }
      addBotMessage(`<div style="color:var(--danger);font-size:.88rem">${escapeHtml(errMsg)}</div>`);
      showToast('Could not get an answer.', 'error');
    } finally {
      isAsking = false;
      els.askBtn.disabled = false;
      els.question.focus();
    }
  }

  /* ---------- Copy code ---------- */
  function injectCopyButtons() {
    if (!els.chatBox) return;
    els.chatBox.querySelectorAll('.bubble.bot pre').forEach(pre => {
      if (pre.parentElement.classList.contains('code-block-wrapper')) return;

      const wrapper = document.createElement('div');
      wrapper.className = 'code-block-wrapper';
      pre.parentNode.insertBefore(wrapper, pre);
      wrapper.appendChild(pre);

      const btn = document.createElement('button');
      btn.className = 'copy-code-btn';
      btn.innerHTML = '<i class="bi bi-clipboard"></i> Copy';
      btn.setAttribute('aria-label', 'Copy code to clipboard');
      wrapper.appendChild(btn);

      btn.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(pre.innerText);
          btn.innerHTML = '<i class="bi bi-check"></i> Copied';
          btn.classList.add('copied');
          setTimeout(() => {
            btn.innerHTML = '<i class="bi bi-clipboard"></i> Copy';
            btn.classList.remove('copied');
          }, 2000);
        } catch (e) {
          showToast('Could not copy to clipboard.', 'error');
        }
      });
    });
  }

  /* ---------- Clear / Export / Reset ---------- */
  function renderPlaceholder() {
    return `<div class="chat-placeholder">
      <div class="ph-icon"><i class="bi bi-chat-left-text"></i></div>
      <div class="ph-title">Ask about the code</div>
      <div class="ph-sub">Open a repository, then ask how it works. Press <kbd>/</kbd> to focus the input.</div>
    </div>`;
  }

  function clearChat() {
    els.chatBox.innerHTML = renderPlaceholder();
    chatHistory = [];
    showToast('Conversation cleared.', 'info', 2200);
  }

  function exportChat() {
    if (!chatHistory.length) { showToast('Nothing to export yet.', 'info', 2200); return; }
    let txt = `RepoSage conversation — ${new Date().toLocaleString()}\n${'='.repeat(40)}\n\n`;
    chatHistory.forEach((c, i) => {
      txt += `Q${i + 1} [${c.mode}]:\n${c.q}\n\n${c.answer}\n\n`;
      if (c.sources && c.sources.length) {
        txt += `Sources: ${c.sources.map(s => s.source).join(', ')}\n`;
      }
      txt += '\n' + '-'.repeat(40) + '\n\n';
    });
    const blob = new Blob([txt], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `repoSage_${new Date().toISOString().slice(0, 10)}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    showToast('Exported.', 'success', 2200);
  }

  async function resetRepo() {
    try {
      await fetch('/reset', { method: 'POST' });
      showToast('Resetting…', 'info');
      setTimeout(() => location.reload(), 500);
    } catch (e) {
      showToast('Unable to reset. Try refreshing.', 'error');
    }
  }

  /* ---------- Segmented mode control ---------- */
  function setMode(mode, button) {
    currentMode = mode;
    document.querySelectorAll('.segment').forEach(s => s.classList.toggle('is-active', s === button));
  }

  /* ---------- Helpers ---------- */
  function escapeHtml(s) {
    if (s === null || s === undefined) return '';
    return String(s).replace(/[&<>"']/g, m => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[m]));
  }

  /* ---------- Friendly error messages ---------- */
  function friendError(msg) {
    const err = new Error(msg);
    err.friendly = true;
    return err;
  }

  function friendlyMessage(res, data) {
    if (!res) {
      return 'Could not reach the service. Please check your connection and try again.';
    }
    const status = res.status;
    if (data && (data.error || data.message)) {
      return data.error || data.message;
    }
    if (status === 429) {
      return 'Too many requests right now. Please wait a minute and try again.';
    }
    if (status === 500 || status === 502 || status === 503 || status === 504) {
      return 'The service is temporarily unavailable. Please try again in a moment.';
    }
    if (status === 400) {
      return 'Your question could not be processed. Please try again.';
    }
    return 'Something went wrong while looking that up. Please try again.';
  }

  /* ---------- Wire up ---------- */
  function init() {
    applyTheme(getPreferredTheme());
    if (els.themeToggle) els.themeToggle.addEventListener('click', toggleTheme);

    if (els.repoUrl) els.repoUrl.addEventListener('input', debounce(updateUrlStatus, 300));

    if (els.exportBtn) els.exportBtn.addEventListener('click', exportChat);
    if (els.clearBtn) els.clearBtn.addEventListener('click', clearChat);

    document.querySelectorAll('.segment').forEach(seg => {
      seg.addEventListener('click', () => setMode(seg.dataset.mode, seg));
    });

    if (els.question) {
      els.question.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') ask();
      });
    }

    document.addEventListener('keydown', (e) => {
      const tag = document.activeElement && document.activeElement.tagName;
      if (e.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(tag)) {
        e.preventDefault();
        els.question.focus();
      }
      if (e.key === 'Escape' && document.activeElement === els.question) {
        els.question.value = '';
      }
    });

    const params = new URLSearchParams(location.search);
    const r = params.get('repo');
    if (r && els.repoUrl.value === '') {
      els.repoUrl.value = r;
      updateUrlStatus();
      ingest();
    } else if (!r) {
      els.chatBox.innerHTML = renderPlaceholder();
    }

    if (window.matchMedia) {
      const mq = window.matchMedia('(prefers-color-scheme: dark)');
      mq.addEventListener('change', (e) => {
        if (!localStorage.getItem(THEME_KEY)) applyTheme(e.matches ? 'dark' : 'light');
      });
    }
  }

  window.setAndIngest = setAndIngest;
  window.ingest = ingest;
  window.ask = ask;

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
