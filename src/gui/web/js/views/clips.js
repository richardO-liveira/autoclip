/**
 * Tela Biblioteca de Clipes: resumo de telemetria, barra <search>, ordenação,
 * cards verticais 9:16 com score viral/hook e abertura do Player Editável.
 */

import { api } from '../api.js';
import { store } from '../store.js';
import {
  escapeHtml,
  formatBytes,
  formatDuration,
  hookPercent,
  icon,
  openClipPlayerModal,
  shortSourceLabel,
  showToast,
  statusBadgeMeta,
} from '../ui.js';

function sortClips(list, mode) {
  const arr = [...list];
  switch (mode) {
    case 'virality_desc':
      return arr.sort((a, b) => Number(b.virality_score || 0) - Number(a.virality_score || 0));
    case 'hook_desc':
      return arr.sort((a, b) => hookPercent(b.hook_strength) - hookPercent(a.hook_strength));
    case 'duration_desc':
      return arr.sort((a, b) => Number(b.duration_seconds || 0) - Number(a.duration_seconds || 0));
    case 'recent_desc':
    default:
      return arr.sort((a, b) => (Date.parse(b.created_at || '') || 0) - (Date.parse(a.created_at || '') || 0));
  }
}

export function renderClips(container, { param = null, isStale = null, signal = null } = {}) {
  let disposed = false;
  const isCancelled = () => disposed || Boolean(isStale?.()) || Boolean(signal?.aborted);
  const onAbort = () => {
    disposed = true;
  };
  if (signal && typeof signal.addEventListener === 'function') {
    if (signal.aborted) {
      disposed = true;
    } else {
      signal.addEventListener('abort', onAbort, { once: true });
    }
  }
  const initialParam = typeof param === 'string' ? param.trim() : '';
  let filterJob = initialParam;
  let filterStatus = '';
  let filterSearch = '';
  let sortMode = 'virality_desc';
  let clips = [];
  let loadError = null;
  let searchTimer = null;
  let reloadSeq = 0;
  let inFlightReload = null;
  let needsAnotherReload = false;
  let lastStorageDirsSig = `${store.getState().settings?.effective_data_dir || store.getState().settings?.data_dir || ''}|${store.getState().settings?.effective_output_dir || store.getState().settings?.output_dir || ''}`;
  const curatingClipIds = new Set();

  function setLoadingState(loading) {
    if (isCancelled()) return;
    const hostEl = container.querySelector('#clips-grid-host');
    if (hostEl) hostEl.setAttribute('aria-busy', loading ? 'true' : 'false');
    const chipEl = container.querySelector('#clips-loading-chip');
    if (chipEl) chipEl.hidden = !loading;
  }

  async function reloadClips() {
    if (isCancelled()) return;
    if (inFlightReload) {
      needsAnotherReload = true;
      return inFlightReload;
    }
    const run = (async () => {
      setLoadingState(true);
      try {
        do {
          needsAnotherReload = false;
          const seq = ++reloadSeq;
          loadError = null;
          try {
            const res = await api.listClips({
              jobId: filterJob,
              status: filterStatus,
              search: filterSearch,
            });
            if (!isCancelled() && seq === reloadSeq) {
              clips = res.clips || [];
              loadError = null;
            }
          } catch (err) {
            if (!isCancelled() && seq === reloadSeq) {
              loadError = err?.message || 'Falha ao carregar clipes.';
              showToast(loadError, 'error');
            }
          }
        } while (needsAnotherReload && !isCancelled());
      } finally {
        if (inFlightReload === run) {
          inFlightReload = null;
        }
        if (!isCancelled()) {
          setLoadingState(false);
        }
      }
    })();
    inFlightReload = run;
    return run;
  }

  function renderSummary(summaryEl, currentList) {
    if (!summaryEl) return;
    const total = currentList.length;
    const approved = currentList.filter((c) => c.status === 'APPROVED').length;
    const pending = currentList.filter((c) => c.status === 'RENDERED').length;
    const avgScore = total
      ? Math.round(currentList.reduce((acc, c) => acc + Number(c.virality_score || 0), 0) / total)
      : 0;

    summaryEl.innerHTML = `
      <div class="kpi-tile">
        <span class="kpi-label">Clipes na visão atual</span>
        <span class="kpi-value tabular">${total}</span>
      </div>
      <div class="kpi-tile">
        <span class="kpi-label">Aprovados</span>
        <span class="kpi-value tabular" style="color:var(--success);">${approved}</span>
      </div>
      <div class="kpi-tile">
        <span class="kpi-label">Aguardando revisão</span>
        <span class="kpi-value tabular" style="color:var(--signal);">${pending}</span>
      </div>
      <div class="kpi-tile">
        <span class="kpi-label">Score Viral médio</span>
        <span class="kpi-value tabular" style="color:var(--accent);">${avgScore}/100</span>
      </div>
    `;
  }

  function renderGrid(gridHost, summaryEl) {
    if (isCancelled() || !gridHost) return;
    const ordered = sortClips(clips, sortMode);
    renderSummary(summaryEl, ordered);

    if (loadError && !ordered.length) {
      gridHost.innerHTML = `
        <div class="card stack-sm" style="grid-column: 1 / -1; text-align:center; padding:2rem;">
          <p class="field-error">${escapeHtml(loadError)}</p>
          <div>
            <button type="button" id="clips-retry-btn" class="btn btn-sm btn-secondary">${icon('refresh', 13)}<span>Tentar novamente</span></button>
          </div>
        </div>
      `;
      gridHost.querySelector('#clips-retry-btn')?.addEventListener('click', async (ev) => {
        const btn = ev.currentTarget;
        if (btn) btn.disabled = true;
        await reloadClips();
        if (!disposed) renderGrid(gridHost, summaryEl);
      });
      return;
    }

    if (!ordered.length) {
      const hasActiveFilters = Boolean(filterJob || filterStatus || filterSearch.trim());
      gridHost.innerHTML = hasActiveFilters
        ? `
          <div class="card stack-sm" style="grid-column: 1 / -1; text-align:center; padding:2rem;">
            <p class="muted">Nenhum clipe corresponde aos filtros atuais. Gere novos cortes em <strong>Estúdio</strong> ou limpe os filtros.</p>
            <div class="btn-row" style="justify-content:center;">
              <button type="button" id="clips-clear-filters-btn" class="btn btn-sm btn-secondary">Limpar filtros</button>
              <a href="#workspace" class="btn btn-sm btn-primary">Ir para Estúdio</a>
            </div>
          </div>
        `
        : `
          <div class="card stack-sm" style="grid-column: 1 / -1; text-align:center; padding:2rem;">
            <p class="muted">Ainda não há clipes gerados. Processe um vídeo em <strong>Estúdio</strong> para criar seus primeiros cortes 9:16.</p>
            <div class="btn-row" style="justify-content:center;">
              <a href="#workspace" class="btn btn-sm btn-primary">Ir para Estúdio</a>
            </div>
          </div>
        `;
      if (hasActiveFilters) {
        gridHost.querySelector('#clips-clear-filters-btn')?.addEventListener('click', async () => {
          filterJob = '';
          filterStatus = '';
          filterSearch = '';
          const searchInp = container.querySelector('#clips-search');
          const jobSel = container.querySelector('#clips-job-filter');
          if (searchInp) searchInp.value = '';
          if (jobSel) jobSel.value = '';
          container.querySelectorAll('[data-clip-status]').forEach((b) => {
            const active = b.dataset.clipStatus === '';
            b.classList.toggle('is-active', active);
            b.setAttribute('aria-selected', String(active));
          });
          await reloadClips();
          if (!isCancelled()) renderGrid(gridHost, summaryEl);
        });
      }
      return;
    }

    gridHost.innerHTML = ordered.map((clip) => {
      const st = statusBadgeMeta(clip.status);
      const vScore = Math.round(Number(clip.virality_score || 0));
      const hPct = hookPercent(clip.hook_strength);
      const tags = Array.isArray(clip.hashtags) ? clip.hashtags.slice(0, 3) : [];
      const rerendering = Boolean(clip.is_rerendering);
      return `
        <article class="clip-card ${rerendering ? 'is-rerendering' : ''}" data-clip-card="${escapeHtml(clip.id)}">
          <button
            type="button"
            class="clip-poster"
            data-play-clip="${escapeHtml(clip.id)}"
            aria-label="Assistir e editar ${escapeHtml(clip.title_overlay || clip.id)}"
          >
            <img src="${escapeHtml(clip.poster_url)}" alt="" loading="lazy">
            <div class="clip-poster-overlay">
              <div class="clip-hud-row">
                ${rerendering
                  ? `<span class="badge badge-rendering">${icon('refresh', 11)}<span>Re-renderizando</span></span>`
                  : `<span class="badge ${st.cls}">${icon(st.icon, 11)}<span>${escapeHtml(st.label)}</span></span>`}
                <span class="clip-score-pill">${escapeHtml(clip?.render_override?.layout_mode ? 'Reenquadrado' : 'Diretor Auto')}</span>
              </div>
              <span class="clip-play-pill" aria-hidden="true">${icon('play', 16)}</span>
              <div class="clip-hud-bottom">
                <div class="clip-hud-row">
                  <span class="clip-score-pill tabular">${icon('sparkles', 11)} Viral ${vScore}</span>
                  <span class="clip-score-pill tabular">${icon('zap', 11)} ${hPct}%</span>
                  <span class="clip-score-pill tabular">${formatDuration(clip.duration_seconds)}</span>
                </div>
              </div>
            </div>
          </button>

          <div class="clip-body">
            <div class="clip-title truncate" title="${escapeHtml(clip.title_overlay || '')}">
              ${escapeHtml(clip.title_overlay || `Clipe ${clip.id}`)}
            </div>
            <p class="clip-caption-preview" title="${escapeHtml(clip.caption_text || '')}">
              ${escapeHtml(clip.caption_text || 'Sem legenda salva — abra para editar.')}
            </p>
            ${tags.length ? `
              <div class="hashtag-row">
                ${tags.map((t) => `<span class="hashtag-pill">${escapeHtml(t)}</span>`).join('')}
              </div>
            ` : ''}
            <div class="field-help tabular clip-meta-line">
              ${formatDuration(clip.start_time)} → ${formatDuration(clip.end_time)}
              • ${clip.file_exists ? formatBytes(clip.file_size_bytes) : '<span style="color:var(--danger);">Arquivo ausente</span>'}
            </div>
            <div class="btn-row" style="margin-block-start:auto; padding-block-start:0.25rem;">
              <button type="button" class="btn btn-xs btn-secondary" data-play-clip="${escapeHtml(clip.id)}" title="Assistir e editar">
                ${icon('play', 12)}<span>Editar</span>
              </button>
              <button type="button" class="btn btn-xs btn-success" data-approve-clip="${escapeHtml(clip.id)}" ${(rerendering || curatingClipIds.has(clip.id)) ? 'disabled' : ''} title="Aprovar clipe" aria-label="Aprovar">${icon('check', 13)}</button>
              <button type="button" class="btn btn-xs btn-danger-outline" data-reject-clip="${escapeHtml(clip.id)}" ${(rerendering || curatingClipIds.has(clip.id)) ? 'disabled' : ''} title="Rejeitar clipe" aria-label="Rejeitar">${icon('x', 13)}</button>
              <button type="button" class="btn btn-xs btn-ghost" data-reveal-clip="${escapeHtml(clip.id)}" title="Mostrar no Explorer" aria-label="Mostrar no Explorer">${icon('folder', 13)}</button>
            </div>
          </div>
        </article>
      `;
    }).join('');

    gridHost.querySelectorAll('[data-play-clip]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const latestOrdered = sortClips(clips, sortMode);
        const clip = latestOrdered.find((c) => c.id === btn.dataset.playClip);
        if (!clip) return;
        openClipPlayerModal(clip, {
          clipsList: latestOrdered,
          onUpdated: async (updated) => {
            if (isCancelled()) return;
            if (updated?.id) {
              applyClipUpdateInPlace(updated);
              return;
            }
            await reloadClips();
            if (!isCancelled()) renderGrid(gridHost, summaryEl);
          },
        });
      });
    });

    gridHost.querySelectorAll('.clip-poster img').forEach((img) => {
      img.addEventListener('load', () => {
        img.hidden = false;
      });
      img.addEventListener('error', () => {
        img.hidden = true;
      });
    });

    const curate = async (id, nextStatus) => {
      const targetClip = clips.find((c) => c.id === id);
      if (!targetClip || targetClip.is_rerendering || curatingClipIds.has(id)) return;
      curatingClipIds.add(id);
      const cardEl = gridHost.querySelector(`[data-clip-card="${CSS.escape(id)}"]`);
      const approveEl = cardEl?.querySelector('[data-approve-clip]');
      const rejectEl = cardEl?.querySelector('[data-reject-clip]');
      if (approveEl) approveEl.disabled = true;
      if (rejectEl) rejectEl.disabled = true;
      try {
        const updated = await api.updateClip(id, { status: nextStatus });
        if (isCancelled()) return;
        showToast(nextStatus === 'APPROVED' ? 'Clipe aprovado!' : 'Clipe rejeitado.', nextStatus === 'APPROVED' ? 'success' : 'info', 2500);
        if (updated?.id) {
          applyClipUpdateInPlace(updated);
        } else {
          renderGrid(gridHost, summaryEl);
        }
      } catch (err) {
        if (!isCancelled()) showToast(err.message, 'error');
      } finally {
        curatingClipIds.delete(id);
        if (!isCancelled()) {
          const latestClip = clips.find((c) => c.id === id);
          const lockBtns = Boolean(latestClip?.is_rerendering);
          if (approveEl && approveEl.isConnected) approveEl.disabled = lockBtns;
          if (rejectEl && rejectEl.isConnected) rejectEl.disabled = lockBtns;
        }
      }
    };

    gridHost.querySelectorAll('[data-approve-clip]').forEach((btn) => {
      btn.addEventListener('click', () => curate(btn.dataset.approveClip, 'APPROVED'));
    });
    gridHost.querySelectorAll('[data-reject-clip]').forEach((btn) => {
      btn.addEventListener('click', () => curate(btn.dataset.rejectClip, 'REJECTED'));
    });
    gridHost.querySelectorAll('[data-reveal-clip]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        if (btn.disabled) return;
        btn.disabled = true;
        try {
          await api.revealClip(btn.dataset.revealClip);
        } catch (err) {
          if (!isCancelled()) showToast(err.message, 'error');
        } finally {
          if (!isCancelled() && btn.isConnected) btn.disabled = false;
        }
      });
    });
  }

  const jobs = store.getState().jobs || [];
  const hasFilterOption = !filterJob || jobs.some((j) => j.id === filterJob);
  container.innerHTML = `
    <div class="stack-lg">
      <section id="clips-summary" class="clips-summary-bar" aria-label="Métricas da biblioteca"></section>

      <section class="card stack-md">
        <search>
          <form class="clips-search-toolbar">
            <div class="clips-filter-controls">
              <div class="field" style="flex:1.4; min-inline-size:13rem;">
                <label for="clips-search" class="field-label">${icon('search', 13)}<span>Buscar título, legenda ou #hashtag</span></label>
                <input id="clips-search" type="search" placeholder="Ex: absurdo, clutch, #shorts…">
              </div>

              <div class="field" style="min-inline-size:11rem;">
                <label for="clips-job-filter" class="field-label">Produção / Job</label>
                <select id="clips-job-filter">
                  <option value="">Todos os jobs</option>
                  ${!hasFilterOption ? `<option value="${escapeHtml(filterJob)}" selected>Job ${escapeHtml(filterJob)}</option>` : ''}
                  ${jobs.map((j) => `<option value="${escapeHtml(j.id)}" ${j.id === filterJob ? 'selected' : ''}>${escapeHtml(shortSourceLabel(j.source_url))} (${escapeHtml(j.id)})</option>`).join('')}
                </select>
              </div>

              <div class="field" style="min-inline-size:11rem;">
                <label for="clips-sort-select" class="field-label">Ordenar por</label>
                <select id="clips-sort-select">
                  <option value="virality_desc">Maior Score Viral</option>
                  <option value="recent_desc">Mais recentes</option>
                  <option value="hook_desc">Maior Força do Gancho</option>
                  <option value="duration_desc">Maior Duração</option>
                </select>
              </div>
            </div>

            <div class="btn-row">
              <div class="tabs-inline" role="tablist" aria-label="Filtrar por status" focusgroup="tablist nomemory">
                <button type="button" class="tab-chip is-active" data-clip-status="" role="tab" aria-selected="true">Todos</button>
                <button type="button" class="tab-chip" data-clip-status="RENDERED" role="tab" aria-selected="false">Prontos</button>
                <button type="button" class="tab-chip" data-clip-status="APPROVED" role="tab" aria-selected="false">Aprovados</button>
                <button type="button" class="tab-chip" data-clip-status="REJECTED" role="tab" aria-selected="false">Rejeitados</button>
              </div>
              <button type="button" class="btn btn-sm btn-secondary" id="clips-open-output-btn">${icon('folder', 14)}<span>Pasta de saída</span></button>
              <span id="clips-loading-chip" class="badge badge-neutral" aria-live="polite" hidden>${icon('refresh', 11)}<span>Atualizando…</span></span>
            </div>
          </form>
        </search>
      </section>

      <section id="clips-grid-host" class="clips-grid" aria-busy="true">
        <div class="loading-shell" style="grid-column: 1 / -1;">
          <progress class="loading-spinner" aria-label="Carregando clipes"></progress>
          <span>Carregando Biblioteca de Clipes…</span>
        </div>
      </section>
    </div>
  `;

  const gridHost = container.querySelector('#clips-grid-host');
  const summaryEl = container.querySelector('#clips-summary');
  const jobFilterSel = container.querySelector('#clips-job-filter');
  if (jobFilterSel && filterJob) {
    jobFilterSel.value = filterJob;
  }
  renderSummary(summaryEl, []);
  setLoadingState(true);

  // Bind submit cleanly via JS (CSP blocks inline JS)
  container.querySelector('search form')?.addEventListener('submit', (ev) => ev.preventDefault());

  container.querySelector('#clips-search')?.addEventListener('input', (ev) => {
    filterSearch = ev.target.value;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(async () => {
      if (isCancelled()) return;
      await reloadClips();
      if (!isCancelled()) renderGrid(gridHost, summaryEl);
    }, 180);
  });

  container.querySelector('#clips-job-filter')?.addEventListener('change', async (ev) => {
    filterJob = ev.target.value;
    await reloadClips();
    if (!isCancelled()) renderGrid(gridHost, summaryEl);
  });

  container.querySelector('#clips-sort-select')?.addEventListener('change', (ev) => {
    sortMode = ev.target.value;
    renderGrid(gridHost, summaryEl);
  });

  container.querySelectorAll('[data-clip-status]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      filterStatus = btn.dataset.clipStatus;
      container.querySelectorAll('[data-clip-status]').forEach((b) => {
        const active = b === btn;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-selected', String(active));
      });
      await reloadClips();
      if (!isCancelled()) renderGrid(gridHost, summaryEl);
    });
  });

  const openOutBtn = container.querySelector('#clips-open-output-btn');
  openOutBtn?.addEventListener('click', async () => {
    if (openOutBtn.disabled) return;
    openOutBtn.disabled = true;
    try {
      await api.openFolder('output');
    } catch (err) {
      if (!isCancelled()) showToast(err.message, 'error');
    } finally {
      if (!isCancelled() && openOutBtn.isConnected) openOutBtn.disabled = false;
    }
  });

  reloadClips().then(() => {
    if (isCancelled()) return;
    renderGrid(gridHost, summaryEl);
  });

  function refreshJobFilterOptions() {
    const sel = container.querySelector('#clips-job-filter');
    if (!sel) return;
    const currentJobs = store.getState().jobs || [];
    const hasFilter = !filterJob || currentJobs.some((j) => j.id === filterJob);
    sel.innerHTML = [
      '<option value="">Todos os jobs</option>',
      !hasFilter ? `<option value="${escapeHtml(filterJob)}" selected>Job ${escapeHtml(filterJob)}</option>` : '',
      ...currentJobs.map((j) => `<option value="${escapeHtml(j.id)}" ${j.id === filterJob ? 'selected' : ''}>${escapeHtml(shortSourceLabel(j.source_url))} (${escapeHtml(j.id)})</option>`),
    ].join('');
    sel.value = filterJob;
  }

  function clipMatchesFilters(clip) {
    if (!clip) return false;
    if (filterJob && clip.job_id !== filterJob) return false;
    if (filterStatus && clip.status !== filterStatus) return false;
    const q = filterSearch.trim().toLowerCase();
    if (q) {
      const tags = Array.isArray(clip.hashtags) ? clip.hashtags : [];
      const hit =
        (clip.title_overlay || '').toLowerCase().includes(q) ||
        (clip.caption_text || '').toLowerCase().includes(q) ||
        (clip.id || '').toLowerCase().includes(q) ||
        tags.some((t) => String(t).toLowerCase().includes(q));
      if (!hit) return false;
    }
    return true;
  }

  function patchCardDom(cardEl, clip) {
    const rerendering = Boolean(clip.is_rerendering);
    cardEl.classList.toggle('is-rerendering', rerendering);
    const posterBtn = cardEl.querySelector('.clip-poster');
    if (posterBtn) {
      posterBtn.setAttribute('aria-label', `Assistir e editar ${clip.title_overlay || clip.id}`);
    }
    const img = cardEl.querySelector('.clip-poster img');
    if (img) {
      if (!clip.poster_url) {
        img.hidden = true;
      } else if (img.getAttribute('src') !== clip.poster_url) {
        img.hidden = false;
        img.src = clip.poster_url;
      }
    }
    const badge = cardEl.querySelector('.clip-hud-row .badge');
    if (badge) {
      if (rerendering) {
        badge.className = 'badge badge-rendering';
        badge.innerHTML = `${icon('refresh', 11)}<span>Re-renderizando</span>`;
      } else {
        const st = statusBadgeMeta(clip.status);
        badge.className = `badge ${st.cls}`;
        badge.innerHTML = `${icon(st.icon, 11)}<span>${escapeHtml(st.label)}</span>`;
      }
    }
    const titleEl = cardEl.querySelector('.clip-title');
    if (titleEl) {
      titleEl.title = clip.title_overlay || '';
      titleEl.textContent = clip.title_overlay || `Clipe ${clip.id}`;
    }
    const capEl = cardEl.querySelector('.clip-caption-preview');
    if (capEl) {
      capEl.title = clip.caption_text || '';
      capEl.textContent = clip.caption_text || 'Sem legenda salva — abra para editar.';
    }
    const metaLine = cardEl.querySelector('.clip-meta-line');
    if (metaLine) {
      metaLine.innerHTML = `${formatDuration(clip.start_time)} → ${formatDuration(clip.end_time)} • ${
        clip.file_exists ? formatBytes(clip.file_size_bytes) : '<span style="color:var(--danger);">Arquivo ausente</span>'
      }`;
    }
    const lockBtns = rerendering || curatingClipIds.has(clip.id);
    const approveEl = cardEl.querySelector('[data-approve-clip]');
    const rejectEl = cardEl.querySelector('[data-reject-clip]');
    if (approveEl) approveEl.disabled = lockBtns;
    if (rejectEl) rejectEl.disabled = lockBtns;
  }

  function applyClipUpdateInPlace(updated) {
    if (!updated?.id || isCancelled() || !gridHost) return false;
    const matches = clipMatchesFilters(updated);
    const idx = clips.findIndex((c) => c.id === updated.id);
    if (!matches) {
      if (idx < 0) return true;
      clips = clips.filter((c) => c.id !== updated.id);
      if (!clips.length) {
        renderGrid(gridHost, summaryEl);
        return true;
      }
      const cardEl = gridHost.querySelector(`[data-clip-card="${CSS.escape(updated.id)}"]`);
      if (cardEl) {
        const hadFocus = cardEl.contains(document.activeElement);
        const fallbackBtn =
          cardEl.nextElementSibling?.querySelector('[data-play-clip]') ||
          cardEl.previousElementSibling?.querySelector('[data-play-clip]');
        cardEl.remove();
        if (hadFocus && fallbackBtn) fallbackBtn.focus({ preventScroll: true });
      }
      renderSummary(summaryEl, sortClips(clips, sortMode));
      return true;
    }

    if (idx >= 0) {
      const prevOrder = sortClips(clips, sortMode).map((c) => c.id);
      const nextClips = [...clips];
      nextClips[idx] = updated;
      const nextOrdered = sortClips(nextClips, sortMode);
      const sameOrder =
        prevOrder.length === nextOrdered.length &&
        prevOrder.every((id, i) => id === nextOrdered[i].id);
      const cardEl = gridHost.querySelector(`[data-clip-card="${CSS.escape(updated.id)}"]`);
      clips = nextClips;
      if (sameOrder && cardEl) {
        patchCardDom(cardEl, updated);
        renderSummary(summaryEl, nextOrdered);
        return true;
      }
      renderGrid(gridHost, summaryEl);
      return true;
    }

    clips = [updated, ...clips];
    renderGrid(gridHost, summaryEl);
    return true;
  }

  function updateCardRerenderingState(cid, isRerendering) {
    if (!cid || !gridHost) return;
    clips = clips.map((c) => (c.id === cid ? { ...c, is_rerendering: isRerendering } : c));
    const card = gridHost.querySelector(`[data-clip-card="${CSS.escape(cid)}"]`);
    if (!card) return;
    card.classList.toggle('is-rerendering', isRerendering);
    const lockBtns = Boolean(isRerendering) || curatingClipIds.has(cid);
    const approveEl = card.querySelector('[data-approve-clip]');
    const rejectEl = card.querySelector('[data-reject-clip]');
    if (approveEl) approveEl.disabled = lockBtns;
    if (rejectEl) rejectEl.disabled = lockBtns;
    const badge = card.querySelector('.clip-hud-row .badge');
    const clip = clips.find((c) => c.id === cid);
    if (badge && clip) {
      if (isRerendering) {
        badge.className = 'badge badge-rendering';
        badge.innerHTML = `${icon('refresh', 11)}<span>Re-renderizando</span>`;
      } else {
        const st = statusBadgeMeta(clip.status);
        badge.className = `badge ${st.cls}`;
        badge.innerHTML = `${icon(st.icon, 11)}<span>${escapeHtml(st.label)}</span>`;
      }
    }
  }

  const unsubClip = store.on('clip_updated', async (updated) => {
    if (isCancelled()) return;
    if (updated?.id) {
      applyClipUpdateInPlace(updated);
      return;
    }
    await reloadClips();
    if (isCancelled()) return;
    renderGrid(gridHost, summaryEl);
  });
  const unsubRerendering = store.on('clip_rerendering', (ev) => {
    if (!isCancelled()) updateCardRerenderingState(ev?.id || ev?.clip_id, true);
  });
  const unsubRerenderFailed = store.on('clip_rerender_failed', (ev) => {
    if (!isCancelled()) updateCardRerenderingState(ev?.id || ev?.clip_id, false);
  });
  const unsubRerenderCancelled = store.on('clip_rerender_cancelled', (ev) => {
    if (!isCancelled()) updateCardRerenderingState(ev?.id || ev?.clip_id, false);
  });
  const unsubJobCreated = store.on('job_created', () => {
    if (!isCancelled()) refreshJobFilterOptions();
  });
  const unsubDone = store.on('job_completed', async () => {
    if (isCancelled()) return;
    refreshJobFilterOptions();
    await reloadClips();
    if (isCancelled()) return;
    renderGrid(gridHost, summaryEl);
  });
  const unsubDeleted = store.on('job_deleted', async (data) => {
    if (isCancelled()) return;
    if (data?.id && filterJob && data.id === filterJob) {
      filterJob = '';
    }
    refreshJobFilterOptions();
    await reloadClips();
    if (isCancelled()) return;
    renderGrid(gridHost, summaryEl);
  });
  const unsubSseReconnected = store.on('sse_reconnected', async () => {
    if (isCancelled()) return;
    refreshJobFilterOptions();
    await reloadClips();
    if (isCancelled()) return;
    renderGrid(gridHost, summaryEl);
  });
  const unsubSettings = store.on('settings_updated', async (data) => {
    if (isCancelled()) return;
    const nextSig = `${data?.effective_data_dir || data?.data_dir || ''}|${data?.effective_output_dir || data?.output_dir || ''}`;
    if (nextSig === lastStorageDirsSig) return;
    lastStorageDirsSig = nextSig;
    await store.refreshJobs().catch(() => {});
    if (isCancelled()) return;
    refreshJobFilterOptions();
    await reloadClips();
    if (isCancelled()) return;
    renderGrid(gridHost, summaryEl);
  });

  return () => {
    disposed = true;
    clearTimeout(searchTimer);
    if (signal && typeof signal.removeEventListener === 'function') {
      signal.removeEventListener('abort', onAbort);
    }
    unsubClip();
    unsubRerendering();
    unsubRerenderFailed();
    unsubRerenderCancelled();
    unsubJobCreated();
    unsubDone();
    unsubDeleted();
    unsubSseReconnected();
    unsubSettings();
  };
}
